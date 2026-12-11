import { readFileSync } from "fs";
import * as path from "path";
import { CfnMapping, CfnOutput, IgnoreMode, RemovalPolicy, Stack, StackProps, Token } from "aws-cdk-lib";
import * as codebuild from "aws-cdk-lib/aws-codebuild";
import * as ecrAssets from "aws-cdk-lib/aws-ecr-assets";
import * as iam from "aws-cdk-lib/aws-iam";
import * as s3 from "aws-cdk-lib/aws-s3";
import * as sagemaker from "aws-cdk-lib/aws-sagemaker";
import { Construct } from "constructs";
import { ContainerImageBuild, NodejsBuild } from "@cdklabs/deploy-time-build";
import {
  deviceFor,
  hasInstanceStorage,
  imageSourceFor,
  instancePoolsFor,
  maxConcurrencyFor,
} from "./decider-endpoint-stack";

/**
 * Pick the component name for a model's Hub id: the part after the slash, lowercased, with any
 * character SageMaker does not allow replaced by a hyphen. 1 to 63 characters.
 */
export function componentNameFor(model: string): string {
  const name = (model.split("/").pop() ?? "")
    .toLowerCase()
    .replace(/[^a-z0-9-]+/g, "-")
    .replace(/^-+|-+$/g, "");
  if (!/^[a-z0-9](-*[a-z0-9]){0,62}$/.test(name)) {
    throw new Error(`${model}: cannot make an inference component name (1 to 63 letters, digits, hyphens) from it`);
  }
  return name;
}

/**
 * Parse the `models` context value: `A,B,C` or `A@rev1,B@rev2` or an array. Returns one entry per
 * model, each with the Hub id and the revision to download. A bare id uses `defaultRevision`.
 */
export interface ModelSpec {
  model: string;
  revision: string;
}
export function parseModels(models: unknown, defaultRevision: string): ModelSpec[] {
  const list = Array.isArray(models) ? models.map(String) : String(models ?? "").split(",");
  const parsed = list
    .map((s) => s.trim())
    .filter(Boolean)
    .map((entry): ModelSpec => {
      const at = entry.indexOf("@");
      return at < 0
        ? { model: entry, revision: defaultRevision }
        : { model: entry.slice(0, at), revision: entry.slice(at + 1) };
    });
  if (parsed.length === 0) {
    throw new Error("models: at least one Hugging Face Hub id is required");
  }
  const seen = new Set<string>();
  for (const { model } of parsed) {
    if (seen.has(model)) throw new Error(`models: ${model} is listed twice`);
    seen.add(model);
  }
  return parsed;
}

const GPU_AMI_VERSION = "al2023-ami-sagemaker-inference-gpu-4-1";
const DLC_REPOSITORY = "strands-decider";
const DLC_DEFAULT_TAG = "serve-sagemaker-cuda-v1";
// Repeated from decider-endpoint-stack.ts; keep in sync.
const DLC_ACCOUNTS: Record<string, string> = {
  "af-south-1": "626614931356", "ap-east-1": "871362719292", "ap-east-2": "975050140332",
  "ap-northeast-1": "763104351884", "ap-northeast-2": "763104351884", "ap-northeast-3": "364406365360",
  "ap-south-1": "763104351884", "ap-south-2": "772153158452", "ap-southeast-1": "763104351884",
  "ap-southeast-2": "763104351884", "ap-southeast-3": "907027046896", "ap-southeast-4": "457447274322",
  "ap-southeast-5": "550225433462", "ap-southeast-6": "633930458069", "ap-southeast-7": "590183813437",
  "ca-central-1": "763104351884", "ca-west-1": "204538143572",
  "cn-north-1": "727897471807", "cn-northwest-1": "727897471807",
  "eu-central-1": "763104351884", "eu-central-2": "380420809688", "eu-north-1": "763104351884",
  "eu-south-1": "692866216735", "eu-south-2": "503227376785",
  "eu-west-1": "763104351884", "eu-west-2": "763104351884", "eu-west-3": "763104351884",
  "il-central-1": "780543022126", "me-central-1": "914824155844", "me-south-1": "217643126080",
  "me-west-1": "124382933778", "mx-central-1": "637423239942",
  "sa-east-1": "763104351884", "sa-west-1": "434457397001",
  "us-east-1": "763104351884", "us-east-2": "763104351884", "us-west-1": "763104351884", "us-west-2": "763104351884",
};

const REPO_ROOT = path.join(__dirname, "..", "..", "..");
const PACKAGE = JSON.parse(readFileSync(path.join(__dirname, "..", "package.json"), "utf8"));
const FETCH_DEPENDENCIES = ["@huggingface/hub", "tsx"].map(
  (name) => `${name}@${(PACKAGE.devDependencies[name] as string).replace(/^[\^~]/, "")}`,
);
const ASSET_EXCLUDE = [
  "*",
  "!pyproject.toml",
  "!README.md",
  "!LICENSE",
  "!src/",
  "!deploy/sagemaker/Dockerfile",
  "**/__pycache__",
  "**/*.egg-info",
];
const DEFAULT_VOLUME_GB = 128;

export interface DeciderICEndpointStackProps extends StackProps {
  /** The shared endpoint name. */
  readonly endpointName: string;
}

/**
 * A SageMaker inference-component-based endpoint for several strands-decider models. The stack
 * builds one S3 bucket, one endpoint and one instance fleet; each model listed in `models` lives
 * in its own InferenceComponent with its own `ComputeResourceRequirements` and `CopyCount`.
 * Clients invoke with `InferenceComponentName=<component>`; PR 134 added that to the runner.
 */
export class DeciderICEndpointStack extends Stack {
  constructor(scope: Construct, id: string, props: DeciderICEndpointStackProps) {
    super(scope, id, props);
    const endpointName = props.endpointName;
    const ctx = (key: string) => this.node.tryGetContext(key);

    const defaultRevision: string = ctx("model_revision") ?? "main";
    const modelsCtx = ctx("models") ?? ctx("model");
    const models = parseModels(modelsCtx, defaultRevision);
    const instanceType: string = ctx("instance_type");
    const instanceCount = Number(ctx("instance_count") ?? 1);
    const device = deviceFor(instanceType);

    const componentMemoryMb = Number(ctx("component_memory_mb") ?? 8000);
    const componentAccelerators = Number(ctx("component_num_accelerators") ?? 1);
    const componentCpuCores: number | undefined = ctx("component_num_cpu_cores") !== undefined && ctx("component_num_cpu_cores") !== ""
      ? Number(ctx("component_num_cpu_cores"))
      : undefined;
    const componentCopyCount = Number(ctx("component_copy_count") ?? 1);
    if (!Number.isInteger(componentMemoryMb) || componentMemoryMb <= 0) {
      throw new Error(`component_memory_mb: a positive whole number of MiB, got ${ctx("component_memory_mb")}`);
    }
    if (!Number.isInteger(componentAccelerators) || componentAccelerators < 0) {
      throw new Error(`component_num_accelerators: a non-negative whole number, got ${ctx("component_num_accelerators")}`);
    }
    if (!Number.isInteger(componentCopyCount) || componentCopyCount <= 0) {
      throw new Error(`component_copy_count: a positive whole number, got ${ctx("component_copy_count")}`);
    }

    // The shared bucket for every model's data. CodeBuild writes <endpoint>/<component>/<revision>/
    // per model; SageMaker copies that prefix to /opt/ml/model when each component starts.
    const bucket = new s3.Bucket(this, "Models", {
      blockPublicAccess: s3.BlockPublicAccess.BLOCK_ALL,
      encryption: s3.BucketEncryption.S3_MANAGED,
      enforceSSL: true,
      removalPolicy: RemovalPolicy.DESTROY,
      autoDeleteObjects: true,
    });

    const role = new iam.Role(this, "ExecutionRole", {
      assumedBy: new iam.ServicePrincipal("sagemaker.amazonaws.com"),
    });
    role.addToPolicy(
      new iam.PolicyStatement({
        actions: ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
        resources: [`arn:${this.partition}:logs:${this.region}:${this.account}:log-group:/aws/sagemaker/*`],
      }),
    );
    role.addToPolicy(new iam.PolicyStatement({ actions: ["cloudwatch:PutMetricData"], resources: ["*"] }));
    bucket.grantRead(role);

    const instancePools = instancePoolsFor(instanceType, ctx("fallback_instance_types"));
    const imageSource = imageSourceFor(ctx("image"), instancePools);
    const imageUri =
      imageSource === "dlc" ? this.dlcImage(role, ctx("dlc_image_tag") || DLC_DEFAULT_TAG) : this.buildImage(role, device);

    const maxConcurrency = String(maxConcurrencyFor(ctx("max_concurrency"), device));
    const deviceMap: string = ctx("device_map") ?? "";
    if (deviceMap && device !== "cuda") {
      throw new Error(`device_map=${deviceMap}: splits a model across GPUs; ${instanceType} has none`);
    }
    const serveArgs: string = ctx("serve_args") ?? "";

    const servingEnvironment = (): Record<string, string> =>
      imageSource === "dlc"
        ? {
            DECIDER_MAX_CONCURRENCY: maxConcurrency,
            ...(deviceMap ? { DECIDER_DEVICE_MAP: deviceMap } : {}),
            DECIDER_ARGS: serveArgs,
          }
        : {
            DECIDER_ARGS: [
              maxConcurrency !== "0" ? `--max-concurrency ${maxConcurrency}` : "",
              deviceMap ? `--device-map ${deviceMap}` : "",
              serveArgs,
            ].filter(Boolean).join(" "),
          };

    // One CfnModel per listed model, each pointing at its own S3 prefix. All share the image,
    // execution role and base serving environment; DECIDER_CHECKPOINT differs per model.
    interface ModelBinding { spec: ModelSpec; component: string; model: sagemaker.CfnModel; }
    const bindings: ModelBinding[] = [];
    for (const spec of models) {
      const component = componentNameFor(spec.model);
      const modelPrefix = `${endpointName}/${component}/${spec.revision}/`;

      // A CodeBuild job (deploy-time-build's NodejsBuild) downloads the model and its base from
      // the Hugging Face Hub and syncs them to s3://<bucket>/<modelPrefix>. It runs again when
      // this model's Hub id or revision changes.
      const modelData = new NodejsBuild(this, `ModelData-${component}`, {
        assets: [{ path: path.join(__dirname, "..", "scripts"), extractPath: "fetch" }],
        nodejsVersion: 22,
        computeType: codebuild.ComputeType.LARGE,
        buildEnvironment: { MODEL: spec.model, MODEL_REVISION: spec.revision },
        buildCommands: [
          `npm install --no-save --no-audit --no-fund ${FETCH_DEPENDENCIES.join(" ")}`,
          'npx tsx fetch-model.ts "$MODEL" "$MODEL_REVISION" model',
        ],
        outputSourceDirectory: "model",
        destinationBucket: bucket,
        destinationKeyPrefix: modelPrefix,
      });

      const checkpointName = spec.model.split("/").pop() ?? spec.model;
      const cfnModel = new sagemaker.CfnModel(this, `Model-${component}`, {
        executionRoleArn: role.roleArn,
        primaryContainer: {
          image: imageUri,
          modelDataSource: {
            s3DataSource: {
              s3Uri: bucket.s3UrlForObject(modelPrefix),
              s3DataType: "S3Prefix",
              compressionType: "None",
            },
          },
          environment: {
            DECIDER_CHECKPOINT: `/opt/ml/model/${checkpointName}`,
            DECIDER_DEVICE: device,
            ...servingEnvironment(),
          },
        },
      });
      cfnModel.node.addDependency(role, modelData);

      bindings.push({ spec, component, model: cfnModel });
    }

    // The shared endpoint config: a pool of instances with no baked-in model. Components ride
    // on top. RoutingConfig is required for IC variants; LEAST_OUTSTANDING_REQUESTS is the
    // default recommendation and what the invoke_endpoint call expects.
    const config = new sagemaker.CfnEndpointConfig(this, "EndpointConfig", {
      executionRoleArn: role.roleArn,
      productionVariants: [
        {
          variantName: "AllTraffic",
          ...(instancePools.length > 1
            ? { instancePools: instancePools.map((t, i) => ({ instanceType: t, priority: i + 1 })) }
            : { instanceType }),
          initialInstanceCount: instanceCount,
          routingConfig: { routingStrategy: "LEAST_OUTSTANDING_REQUESTS" },
          inferenceAmiVersion: ctx("inference_ami_version") || (device === "cuda" ? GPU_AMI_VERSION : undefined),
          volumeSizeInGb: hasInstanceStorage(instanceType) ? undefined : Number(ctx("volume_size_gb") ?? DEFAULT_VOLUME_GB),
          modelDataDownloadTimeoutInSeconds: 3600,
          containerStartupHealthCheckTimeoutInSeconds: 1800,
        },
      ],
    });

    const endpoint = new sagemaker.CfnEndpoint(this, "Endpoint", {
      endpointName,
      endpointConfigName: config.attrEndpointConfigName,
    });

    // One InferenceComponent per model. Components share the variant's instance pool; SageMaker
    // places copies to fit ComputeResourceRequirements.
    const componentOutputs: Record<string, string> = {};
    for (const binding of bindings) {
      const ic = new sagemaker.CfnInferenceComponent(this, `Component-${binding.component}`, {
        inferenceComponentName: binding.component,
        endpointName,
        variantName: "AllTraffic",
        specification: {
          modelName: binding.model.attrModelName,
          computeResourceRequirements: {
            minMemoryRequiredInMb: componentMemoryMb,
            numberOfAcceleratorDevicesRequired: componentAccelerators,
            ...(componentCpuCores !== undefined ? { numberOfCpuCoresRequired: componentCpuCores } : {}),
          },
          startupParameters: {
            modelDataDownloadTimeoutInSeconds: 3600,
            containerStartupHealthCheckTimeoutInSeconds: 1800,
          },
        },
        runtimeConfig: { copyCount: componentCopyCount },
      });
      ic.node.addDependency(endpoint);
      componentOutputs[binding.spec.model] = binding.component;
    }

    new CfnOutput(this, "EndpointName", { value: endpoint.attrEndpointName });
    new CfnOutput(this, "Device", { value: device });
    new CfnOutput(this, "ImageUri", { value: imageUri });
    new CfnOutput(this, "InvokeUrl", {
      value: `https://runtime.sagemaker.${this.region}.${this.urlSuffix}/endpoints/${endpointName}/invocations`,
    });
    new CfnOutput(this, "InferenceComponents", { value: JSON.stringify(componentOutputs) });
  }

  private dlcImage(role: iam.IRole, tag: string): string {
    const region = this.region;
    let account: string;
    if (Token.isUnresolved(region)) {
      const mapping = new CfnMapping(this, "DlcAccounts", {
        mapping: Object.fromEntries(Object.entries(DLC_ACCOUNTS).map(([r, a]) => [r, { account: a }])),
      });
      account = mapping.findInMap(region, "account");
    } else {
      const known = DLC_ACCOUNTS[region];
      if (!known) {
        throw new Error(`${region}: no Deep Learning Containers registry; use -c image=build, or a region from DLC_ACCOUNTS`);
      }
      account = known;
    }
    role.addToPrincipalPolicy(
      new iam.PolicyStatement({
        actions: ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer", "ecr:BatchCheckLayerAvailability"],
        resources: [`arn:${this.partition}:ecr:${region}:${account}:repository/${DLC_REPOSITORY}`],
      }),
    );
    role.addToPrincipalPolicy(new iam.PolicyStatement({ actions: ["ecr:GetAuthorizationToken"], resources: ["*"] }));
    return `${account}.dkr.ecr.${region}.${this.urlSuffix}/${DLC_REPOSITORY}:${tag}`;
  }

  private buildImage(role: iam.IRole, device: "cuda" | "cpu"): string {
    const image = new ContainerImageBuild(this, "Image", {
      directory: REPO_ROOT,
      file: "deploy/sagemaker/Dockerfile",
      exclude: ASSET_EXCLUDE,
      ignoreMode: IgnoreMode.DOCKER,
      buildArgs: { DEVICE: device },
      platform: ecrAssets.Platform.LINUX_AMD64,
    });
    image.repository.grantPull(role);
    return image.imageUri;
  }
}
