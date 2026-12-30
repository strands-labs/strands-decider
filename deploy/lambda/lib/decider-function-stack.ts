import * as path from "path";
import {
  Annotations,
  CfnOutput,
  CustomResource,
  Duration,
  FileSystem,
  IgnoreMode,
  RemovalPolicy,
  Stack,
  StackProps,
} from "aws-cdk-lib";
import * as codebuild from "aws-cdk-lib/aws-codebuild";
import * as ecrAssets from "aws-cdk-lib/aws-ecr-assets";
import * as iam from "aws-cdk-lib/aws-iam";
import * as lambda from "aws-cdk-lib/aws-lambda";
import * as logs from "aws-cdk-lib/aws-logs";
import { Construct } from "constructs";
import { ContainerImageBuild } from "@cdklabs/deploy-time-build";
import { createHash } from "crypto";

const MODEL_NEEDED = "set the model: -c model=<Hub id, or s3://bucket/prefix/>";
// Shown at synth for a model whose name does not say it is v2: a v1 checkpoint only fails once the
// image build has fetched it, minutes into `cdk deploy`.
export const V2_ONLY =
  "deploy/lambda serves only v2 model checkpoints, which have a decision_config.json. A v1 " +
  "checkpoint (a strands_decider_config.json) fails the image build. To serve a v1 model on " +
  "Lambda, check out release v0.5.0 and follow deploy/lambda/README.md there.";

/**
 * The stack name for a model: its name, lowercased, with every character other than a letter,
 * digit or hyphen replaced by a hyphen, and `-lambda` after it.
 * StrandsAgents/strands-decider-E2B-gemma4-v2-2611 -> strands-decider-e2b-gemma4-v2-2611-lambda.
 * An s3:// checkpoint's name is its last path part with 8 hex digits of the URI's sha256, so that
 * checkpoints of one name under different prefixes or buckets get stacks of their own. A name that
 * would start with a digit, such as a dated directory's, gets `model-` before it.
 */
export function stackNameFor(model: string): string {
  if (!model) throw new Error(MODEL_NEEDED);
  const trimmed = model.replace(/\/+$/, "");
  let base = trimmed.split("/").pop() ?? "";
  if (trimmed.startsWith("s3://")) base += `-${createHash("sha256").update(trimmed).digest("hex").slice(0, 8)}`;
  const slug = base
    .toLowerCase()
    .replace(/[^a-z0-9-]+/g, "-")
    .replace(/^-+|-+$/g, "");
  const name = /^[0-9]/.test(slug) ? `model-${slug}` : slug;
  if (!/^[a-z][a-z0-9-]{0,120}$/.test(name)) {
    throw new Error(`${model}: cannot make a CloudFormation stack name (a letter, then letters, digits, hyphens) from it`);
  }
  return `${name}-lambda`;
}

/**
 * An s3:// checkpoint's bucket and its key prefix, ending in "/", or undefined for a Hub id. The
 * build role's grant is scoped to the prefix, so it must be a real one: a bucket name S3 allows, a
 * prefix that is not empty, and no wildcard (`*`, `?`) in either.
 */
export function parseS3Checkpoint(model: string): { bucket: string; prefix: string } | undefined {
  if (!model.startsWith("s3://")) return undefined;
  const m = /^s3:\/\/([^/]+)\/(.+)$/.exec(model);
  if (!m) throw new Error(`an s3:// checkpoint needs a bucket and a prefix: ${model}`);
  const bucket = m[1];
  const prefix = m[2].replace(/\/*$/, "/");
  if (!/^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$/.test(bucket)) throw new Error(`not an S3 bucket name: ${bucket}`);
  if (/[*?]/.test(prefix) || prefix === "/") throw new Error(`not a checkpoint prefix: ${m[2]}`);
  return { bucket, prefix };
}

/** A true/false setting, which `-c key=value` gives as a string. */
function flag(value: unknown, name: string): boolean {
  if (value === undefined || value === false || value === "false") return false;
  if (value === true || value === "true") return true;
  throw new Error(`${name} must be true or false, not ${JSON.stringify(value)}`);
}

const REPO_ROOT = path.join(__dirname, "..", "..", "..");

// The build uploads this directory to S3; keep only what the image needs, as
// Dockerfile.dockerignore does for a plain docker build.
const ASSET_EXCLUDE = [
  "*",
  "!pyproject.toml",
  "!README.md",
  "!LICENSE",
  "!src/",
  "!deploy/lambda/Dockerfile",
  "!deploy/lambda/LLAMA_CPP_REV",
  "!deploy/lambda/patches/",
  "!deploy/lambda/requirements/",
  "!deploy/lambda/function/",
  "!deploy/lambda/scripts/",
  "**/__pycache__",
  "**/*.egg-info",
];

/**
 * The strands-decider Lambda function for a model checkpoint with a decision_config.json
 * (README.md): the image, built from the checkpoint with its decoder and vision tower converted
 * for llama.cpp, the function, its `live` alias and that alias's IAM-authenticated Function URL.
 * Settings are CDK context values (cdk.json, or -c key=value): `model`, a Hugging Face Hub id or an
 * s3:// URI of a checkpoint directory; `model_revision`; `model_digest`, the checkpoint's manifest
 * digest, to refuse any other; and `max_request_tokens`, the most tokens one request may forward.
 * `snapstart`, on in cdk.json, restores new execution environments from a snapshot taken once the
 * model has loaded (README.md, SnapStart); false turns it off.
 */
export class DeciderFunctionStack extends Stack {
  constructor(scope: Construct, id: string, props?: StackProps) {
    super(scope, id, props);
    const ctx = (key: string) => this.node.tryGetContext(key);
    const model = String(ctx("model") ?? "");
    if (!model) throw new Error(MODEL_NEEDED);
    const s3 = parseS3Checkpoint(model);
    if (!/v2/i.test(model.replace(/\/+$/, "").split("/").pop() ?? "")) {
      Annotations.of(this).addWarningV2("strands-decider:v2-only", `${model}: ${V2_ONLY}`);
    }
    const digest = String(ctx("model_digest"));
    if (digest && !/^[0-9a-f]{64}$/.test(digest)) throw new Error(`model_digest must be a sha256, not ${digest}`);
    // The default keeps the slowest request measured within the function's timeout, and a larger
    // one gets a 422 naming its size before any work (README.md, Limits). Digits only, since
    // Number("") is 0, which lifts the limit.
    const maxRequestTokens = String(ctx("max_request_tokens"));
    if (!/^\d+$/.test(maxRequestTokens)) {
      throw new Error(`max_request_tokens must be a whole number, 0 for no limit, not ${JSON.stringify(maxRequestTokens)}`);
    }
    const snapStart = flag(ctx("snapstart"), "snapstart");

    // Builds the image in AWS CodeBuild during `cdk deploy` (deploy-time-build) and publishes it to
    // an ECR repository that belongs to the stack. The build downloads the checkpoint and converts
    // it with llama.cpp's own converter, so the image holds the model.
    const buildArgs = {
      MODEL: model,
      MODEL_REVISION: ctx("model_revision"),
      MODEL_DIGEST: digest,
    };
    const image = new ContainerImageBuild(this, "Image", {
      directory: REPO_ROOT,
      file: "deploy/lambda/Dockerfile",
      exclude: ASSET_EXCLUDE,
      ignoreMode: IgnoreMode.DOCKER,
      buildArgs,
      // An s3:// checkpoint is read with the CodeBuild project's role, through the container
      // credentials endpoint; its path goes in as a BuildKit secret, so no layer or image setting
      // holds it. A Hub checkpoint's build gets no credentials.
      buildSecrets: s3 ? { aws_container_credentials_uri: "env=AWS_CONTAINER_CREDENTIALS_RELATIVE_URI" } : undefined,
      platform: ecrAssets.Platform.LINUX_ARM64,
    });
    if (s3) {
      // Read-only access to the checkpoint's own prefix; nothing changes on the bucket.
      const bucketArn = `arn:${this.partition}:s3:::${s3.bucket}`;
      image.grantPrincipal.addToPrincipalPolicy(
        new iam.PolicyStatement({ actions: ["s3:GetObject"], resources: [`${bucketArn}/${s3.prefix}*`] }),
      );
      image.grantPrincipal.addToPrincipalPolicy(
        new iam.PolicyStatement({
          actions: ["s3:ListBucket"],
          resources: [bucketArn],
          conditions: { StringLike: { "s3:prefix": [`${s3.prefix}*`] } },
        }),
      );
    }
    // deploy-time-build builds on a SMALL instance. The conversion holds the checkpoint on disk and
    // its BF16 GGUF in memory, so its project gets an XLARGE one, with a name that
    // starts with the stack's, and its log group belongs to the stack, as does the build trigger's,
    // so that `cdk destroy` deletes them.
    const projects = this.node.children.filter(
      (c): c is codebuild.Project => c instanceof codebuild.Project && c.node.id.startsWith("ContainerImageBuildArm64"),
    );
    if (projects.length !== 1) throw new Error(`expected deploy-time-build's arm64 project, found ${projects.length}`);
    const project = projects[0].node.defaultChild as codebuild.CfnProject;
    const projectName = `${this.stackName}-image-build`;
    project.addPropertyOverride("Environment.ComputeType", codebuild.ComputeType.X_LARGE);
    project.addPropertyOverride("Name", projectName);
    const buildLogs = new logs.LogGroup(this, "BuildLogs", {
      logGroupName: `/aws/codebuild/${projectName}`,
      retention: logs.RetentionDays.TWO_WEEKS,
      removalPolicy: RemovalPolicy.DESTROY,
    });
    const triggers = this.node
      .findAll()
      .filter(
        (c): c is lambda.Function =>
          c instanceof lambda.Function && c.node.id.startsWith("DeployTimeBuildCustomResourceHandler"),
      );
    if (triggers.length !== 1) throw new Error(`expected deploy-time-build's trigger function, found ${triggers.length}`);
    const triggerLogs = new logs.LogGroup(this, "TriggerLogs", {
      logGroupName: `/aws/lambda/${triggers[0].functionName}`,
      retention: logs.RetentionDays.TWO_WEEKS,
      removalPolicy: RemovalPolicy.DESTROY,
    });
    (image.node.findChild("Resource") as CustomResource).node.addDependency(buildLogs, triggerLogs);

    const logGroup = new logs.LogGroup(this, "Logs", {
      retention: logs.RetentionDays.TWO_WEEKS,
      removalPolicy: RemovalPolicy.DESTROY,
    });
    const fn = new lambda.DockerImageFunction(this, "Function", {
      code: image.toLambdaDockerImageCode(),
      architecture: lambda.Architecture.ARM_64,
      // The most Lambda gives, and the only size with 6 vCPUs.
      memorySize: 10240,
      timeout: Duration.minutes(15),
      logGroup,
      environment: { DECIDER_MAX_REQUEST_TOKENS: maxRequestTokens },
      // SnapStart snapshots the environment once the model has loaded, when a version is
      // published, and restores new environments from it. Lambda bills the snapshot for as long as
      // the version exists.
      snapStart: snapStart ? lambda.SnapStartConf.ON_PUBLISHED_VERSIONS : undefined,
      // Each deploy that changes the function publishes a version, and CloudFormation deletes the
      // one it replaces.
      currentVersionOptions: { removalPolicy: RemovalPolicy.DESTROY },
    });
    // CDK publishes a new version, which the `live` alias then serves, only when the hash of the
    // function's settings changes. The image is built during the deploy, so its tag is not known
    // when CDK computes that hash: a new image alone would leave `live` on the old version.
    // Hashing what the build reads, the source files and the build arguments, publishes a new
    // version whenever the image can differ.
    fn.invalidateVersionBasedOn(
      FileSystem.fingerprint(REPO_ROOT, { exclude: ASSET_EXCLUDE, ignoreMode: IgnoreMode.DOCKER }) +
        JSON.stringify(buildArgs),
    );
    if (snapStart) {
      Annotations.of(fn).acknowledgeWarning(
        "@aws-cdk/aws-lambda:snapStartRequirePublish",
        "the `live` alias below publishes the version",
      );
    }
    const alias = new lambda.Alias(this, "Live", { aliasName: "live", version: fn.currentVersion });
    const url = alias.addFunctionUrl({ authType: lambda.FunctionUrlAuthType.AWS_IAM });

    new CfnOutput(this, "FunctionUrl", { value: url.url });
    new CfnOutput(this, "FunctionArn", { value: alias.functionArn });
    new CfnOutput(this, "LogGroup", { value: logGroup.logGroupName });
    new CfnOutput(this, "BuildLogGroup", { value: buildLogs.logGroupName });
    new CfnOutput(this, "SnapStart", { value: String(snapStart) });
  }
}
