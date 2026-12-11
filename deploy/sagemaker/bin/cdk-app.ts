#!/usr/bin/env node
import { App } from "aws-cdk-lib";
import { DeciderEndpointStack, endpointNameFor } from "../lib/decider-endpoint-stack";
import { DeciderICEndpointStack } from "../lib/decider-ic-endpoint-stack";

const app = new App();
const env = { account: process.env.CDK_DEFAULT_ACCOUNT, region: process.env.CDK_DEFAULT_REGION };

// `endpoint_type=classic` (default): one stack and endpoint per model, both named after it, so
// several models can be deployed side by side in one account and region.
// `endpoint_type=ic`: one inference-component-based endpoint, named by `endpoint_name`, hosting
// every model listed in `models` (comma-separated Hub ids, each optionally `id@revision`) as its
// own InferenceComponent. One instance fleet shared across components.
const endpointType = String(app.node.tryGetContext("endpoint_type") ?? "classic");
if (endpointType === "classic") {
  const endpointName = endpointNameFor(app.node.tryGetContext("model"));
  new DeciderEndpointStack(app, endpointName, { endpointName, env });
} else if (endpointType === "ic") {
  const endpointName = String(app.node.tryGetContext("endpoint_name") ?? "strands-decider-ic");
  new DeciderICEndpointStack(app, endpointName, { endpointName, env });
} else {
  throw new Error(`endpoint_type=${endpointType}: use "classic" (one model per endpoint) or "ic" (inference components)`);
}
