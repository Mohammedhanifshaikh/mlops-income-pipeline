import os

# Keep test predictions out of the real log
os.environ["PREDICTION_LOG"] = "/tmp/test_predictions.jsonl"
