# Shared by the deploy stacks

[`scripts/fetch-model.ts`](scripts/fetch-model.ts) downloads a strands-decider model from the
Hugging Face Hub, and for v1 models the base model it loads, in the layout the containers load from
`/opt/ml/model`. The [SageMaker](../sagemaker/README.md) and [EKS](../eks/README.md) stacks run it
in AWS CodeBuild during `cdk deploy`, with the `@huggingface/hub` and `tsx` versions that
`package.json` here pins: both take the build's settings from
[`fetch-model-build.ts`](fetch-model-build.ts). A change here changes every stack that uses it.

To type-check it:

```bash
cd deploy/common
npm install
npm run build
```

To run it by hand, from this folder:

```bash
npx tsx scripts/fetch-model.ts <Hub id> <revision> <out dir>
```
