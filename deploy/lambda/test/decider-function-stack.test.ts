// DeciderFunctionStack, synthesized with cdk.json's settings: its Function URL's auth, the build
// role's S3 grant, the request limit, the stack name, and the settings it refuses (README.md).
// Run: npm test.
import { strict as assert } from "node:assert";
import { readFileSync } from "node:fs";
import * as path from "node:path";
import { test } from "node:test";
import { App } from "aws-cdk-lib";
import { Annotations, Match, Template } from "aws-cdk-lib/assertions";
import { DeciderFunctionStack, parseS3Checkpoint, stackNameFor, V2_ONLY } from "../lib/decider-function-stack";

const ENV = { account: "123456789012", region: "us-east-1" };
const CDK_JSON = JSON.parse(readFileSync(path.join(__dirname, "..", "cdk.json"), "utf8")).context;

/** The stack, with `context` over cdk.json's. */
function stack(context: Record<string, unknown>): DeciderFunctionStack {
  const app = new App({ context: { ...CDK_JSON, ...context } });
  return new DeciderFunctionStack(app, "decider-test", { env: ENV });
}

function synth(context: Record<string, unknown>): Template {
  return Template.fromStack(stack(context));
}

const S3 = { model: "s3://my-bucket/models/e2b/" };

test("the Function URL needs SigV4 and grants no one access", () => {
  const t = synth(S3);
  t.resourceCountIs("AWS::Lambda::Url", 1);
  t.hasResourceProperties("AWS::Lambda::Url", { AuthType: "AWS_IAM" });
  t.resourceCountIs("AWS::Lambda::Permission", 0);
});

test("the build reads only the checkpoint's prefix, in the stack's partition", () => {
  const t = synth(S3);
  const s3 = Object.values(t.findResources("AWS::IAM::Policy"))
    .flatMap((p: any) => p.Properties.PolicyDocument.Statement)
    .filter((s: any) => [s.Action].flat().some((a: string) => a.startsWith("s3:")));
  const checkpoint = s3.filter((s: any) => JSON.stringify(s.Resource).includes("my-bucket"));
  assert.equal(checkpoint.length, 2);
  const get = checkpoint.find((s: any) => s.Action === "s3:GetObject");
  assert.deepEqual(get.Resource, { "Fn::Join": ["", ["arn:", { Ref: "AWS::Partition" }, ":s3:::my-bucket/models/e2b/*"]] });
  const list = checkpoint.find((s: any) => s.Action === "s3:ListBucket");
  assert.deepEqual(list.Condition, { StringLike: { "s3:prefix": ["models/e2b/*"] } });
  // Every other S3 grant is CDK's own, on its asset bucket.
  for (const s of s3.filter((x: any) => !checkpoint.includes(x))) {
    assert.match(JSON.stringify(s.Resource), /cdk-hnb659fds-assets/);
  }
  t.hasResourceProperties("Custom::CDKContainerImageBuild", {
    buildCommand: Match.stringLikeRegexp("--secret id=aws_container_credentials_uri"),
  });
});

test("the build pushes only to the stack's own repository", () => {
  const t = synth(S3);
  const ecr = Object.values(t.findResources("AWS::IAM::Policy"))
    .flatMap((p: any) => p.Properties.PolicyDocument.Statement)
    .filter((s: any) => [s.Action].flat().some((a: string) => a.startsWith("ecr:")));
  const repo = Object.keys(t.findResources("AWS::ECR::Repository"));
  assert.equal(repo.length, 1);
  for (const s of ecr) {
    if (s.Action === "ecr:GetAuthorizationToken") assert.equal(s.Resource, "*"); // ECR allows no other
    else assert.deepEqual(s.Resource, { "Fn::GetAtt": [repo[0], "Arn"] });
  }
});

test("the default model is a Hub checkpoint, whose build gets no credentials and no S3 grant", () => {
  const t = synth({});
  const build = Object.values(t.findResources("Custom::CDKContainerImageBuild"))[0] as any;
  assert.match(build.Properties.buildCommand, /MODEL=StrandsAgents\/strands-decider-E2B-gemma4-v2-2611 /);
  assert.match(build.Properties.buildCommand, /MODEL_REVISION=main /);
  assert.doesNotMatch(build.Properties.buildCommand, /--secret/);
  const s3 = Object.values(t.findResources("AWS::IAM::Policy"))
    .flatMap((p: any) => p.Properties.PolicyDocument.Statement)
    .filter((s: any) => [s.Action].flat().some((a: string) => a.startsWith("s3:")));
  assert.ok(s3.length > 0);
  for (const s of s3) assert.match(JSON.stringify(s.Resource), /cdk-hnb659fds-assets/); // CDK's own
});

test("the request limit is cdk.json's 16,384, set by max_request_tokens, and a whole number", () => {
  synth({}).hasResourceProperties("AWS::Lambda::Function", {
    Environment: { Variables: { DECIDER_MAX_REQUEST_TOKENS: "16384" } },
  });
  for (const value of [8192, "8192", 0]) {
    synth({ max_request_tokens: value }).hasResourceProperties("AWS::Lambda::Function", {
      Environment: { Variables: { DECIDER_MAX_REQUEST_TOKENS: String(value) } },
    });
  }
  for (const value of ["", " ", "-1", "1.5", "1e4", "many"]) {
    assert.throws(() => synth({ max_request_tokens: value }), /max_request_tokens must be a whole number/, value);
  }
});

test("the checkpoint digest goes to the build", () => {
  const digest = "a".repeat(64);
  synth({ ...S3, model_digest: digest }).hasResourceProperties("Custom::CDKContainerImageBuild", {
    buildCommand: Match.stringLikeRegexp(`MODEL_DIGEST=${digest}`),
  });
  assert.throws(() => synth({ ...S3, model_digest: "abc" }), /model_digest must be a sha256/);
});

test("an s3:// checkpoint needs a real bucket and prefix", () => {
  assert.deepEqual(parseS3Checkpoint("s3://my-bucket/a/b"), { bucket: "my-bucket", prefix: "a/b/" });
  assert.equal(parseS3Checkpoint("StrandsAgents/x"), undefined);
  for (const bad of ["s3://my-bucket", "s3://my-bucket/", "s3://my-bucket//", "s3://my-bucket/a*", "s3://my-bucket/a?b", "s3://My_Bucket/a", "s3://b/a"]) {
    assert.throws(() => parseS3Checkpoint(bad), Error, bad);
  }
  assert.throws(() => synth({ model: "" }), /set the model/);
});

test("a stack is named after its model, and checkpoints of one name in different places get different stacks", () => {
  assert.equal(stackNameFor("StrandsAgents/strands-decider-E2B-gemma4-v2-2611"), "strands-decider-e2b-gemma4-v2-2611-lambda");
  const a = stackNameFor("s3://b1/teamA/e2b/");
  const b = stackNameFor("s3://b1/teamB/e2b/");
  assert.notEqual(a, b);
  assert.match(a, /^e2b-[0-9a-f]{8}-lambda$/);
  assert.equal(stackNameFor("s3://b1/teamA/e2b"), a);
  assert.match(stackNameFor("s3://b1/ckpts/20261101/"), /^model-20261101-[0-9a-f]{8}-lambda$/);
  assert.throws(() => stackNameFor(""), /set the model/);
});

test("a model whose name does not say v2 gets a warning at synth that v1 is not served", () => {
  const warnings = (model: string) =>
    Annotations.fromStack(stack({ model })).findWarning("*", Match.stringLikeRegexp("serves only v2"));
  assert.equal(warnings(CDK_JSON.model).length, 0);
  assert.equal(warnings("StrandsAgents/strands-decider-E2B-gemma4-v2-2611").length, 0);
  assert.equal(warnings("s3://my-bucket/models/e2b-v2/").length, 0);
  for (const model of ["StrandsAgents/strands-decider-E2B-gemma4-v1-2610", "s3://my-bucket/models/e2b/"]) {
    const found = warnings(model);
    assert.equal(found.length, 1, model);
    assert.match(String(found[0].entry.data), /v0\.5\.0/);
  }
  assert.match(V2_ONLY, /decision_config\.json/);
});

test("SnapStart is on by default, snapshotting published versions, and snapstart=false turns it off", () => {
  const image = (t: Template) =>
    Object.values(t.findResources("AWS::Lambda::Function")).find((f: any) => f.Properties.PackageType === "Image") as any;
  assert.deepEqual(image(synth({})).Properties.SnapStart, { ApplyOn: "PublishedVersions" });
  for (const value of [true, "true"]) {
    assert.deepEqual(image(synth({ snapstart: value })).Properties.SnapStart, { ApplyOn: "PublishedVersions" });
  }
  for (const value of [false, "false"]) {
    assert.equal(image(synth({ snapstart: value })).Properties.SnapStart, undefined);
  }
  assert.throws(() => synth({ snapstart: "yes" }), /snapstart must be true or false/);
});
