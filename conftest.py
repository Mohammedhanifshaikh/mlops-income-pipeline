import os

# Keep test traffic out of the real logs and never call a real LLM in tests
os.environ["PREDICTION_LOG"] = "/tmp/test_predictions.jsonl"
os.environ["LLM_CALL_LOG"] = "/tmp/test_llm_calls.jsonl"
os.environ["LLM_BACKEND"] = "mock"
