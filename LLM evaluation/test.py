import pandas as pd
import mlflow
from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=api_key)

eval_data = pd.DataFrame(
    {
        "input": [
            "What is MLflow?",
            "What is spark?",
        ],
        "ground_truth": [
            "MLflow is an open-source platform to manage the entire lifecycle of machine learning projects. "
            "Think of it as a control center for all your ML experiments and models — it helps you track, "
            "compare, and organize your work.",

            "Apache Spark is a fast, distributed system for big data processing. "
            "It allows you to process massive datasets, run ML, and perform streaming "
            "analytics efficiently, often much faster than traditional systems.",
        ],
    }
)

mlflow.set_experiment("LLM Evaluation")

system_prompt = "Answer the following question in two sentences"

for index, row in eval_data.iterrows():

    with mlflow.start_run(run_name=f"question_{index}"):

        question = row["input"]
        ground_truth = row["ground_truth"]

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
            temperature=0,
        )

        answer = response.choices[0].message.content

        # ✅ log parameters (only once per run)
        mlflow.log_param("model", "llama-3.3-70b-versatile")
        mlflow.log_param("input", question)
        mlflow.log_param("ground_truth", ground_truth)

        # Better to log answer as artifact or tag (not param)
        mlflow.set_tag("output", answer)

        # simple evaluation score
        gt_words = set(ground_truth.lower().split())
        ans_words = set(answer.lower().split())

        overlap = len(gt_words.intersection(ans_words)) / len(gt_words)
        mlflow.log_metric("overlap_score", overlap)
        mlflow.log_metric("score", overlap)
        print(f"Logged score {overlap} for question {index}")

print("Evaluation logged to MLflow successfully!")