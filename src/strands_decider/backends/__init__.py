"""Runtimes for model checkpoints, one framework each, imported on their own so that a runtime's
dependencies are needed only where it runs. Each implements
`strands_decider.decision.DecisionBackend`: transformers.py on torch, and llama_cpp.py, without
torch, for the Lambda function."""
