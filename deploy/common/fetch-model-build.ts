// How a deploy stack runs scripts/fetch-model.ts in AWS CodeBuild during `cdk deploy`: the props
// for deploy-time-build's NodejsBuild, apart from the compute type and the destination, which each
// stack sets. No CDK imports, so a stack imports this without installing anything here.
import { readFileSync } from "fs";
import * as path from "path";

const PACKAGE = JSON.parse(readFileSync(path.join(__dirname, "package.json"), "utf8"));

// The script's dependencies, at the versions package.json pins, so the build and a local
// `npm run build` here agree.
const DEPENDENCIES = ["@huggingface/hub", "tsx"].map(
  (name) => `${name}@${(PACKAGE.devDependencies[name] as string).replace(/^[\^~]/, "")}`,
);

/** NodejsBuild props that write `model` at `revision` to the build's output, `model/`. */
export function fetchModelBuild(model: string, revision: string) {
  return {
    assets: [{ path: path.join(__dirname, "scripts"), extractPath: "fetch" }],
    nodejsVersion: 22,
    buildEnvironment: { MODEL: model, MODEL_REVISION: revision },
    buildCommands: [
      `npm install --no-save --no-audit --no-fund ${DEPENDENCIES.join(" ")}`,
      'npx tsx fetch-model.ts "$MODEL" "$MODEL_REVISION" model',
    ],
    outputSourceDirectory: "model",
  };
}
