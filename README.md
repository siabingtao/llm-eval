# LLM Evaluation Framework

This repository provides a python-based evaluation framework for RAG chatbots using DeepEval (https://github.com/confident-ai/deepeval) library. 

It uses AWS Bedrock Claude 3 Haiku as the evaluator LLM instead of OpenAI (default evaluator LLM in DeepEval), with additional guardrails to ensure robust and error-free evaluation.

Using DeepEval directly with Claude 3 Haiku often leads to errors during evaluation due to invalid parsing of JSON outputs. This repository provides additional guardrails to overcome this issue by overwriting the default prompt templates to better enforce JSON outputs and uses Pydantic to enforce JSOn schema validation.


## Project Structure
```
llm-eval/
├── config/
│   └── config.py              # Configuration for AWS Bedrock model (used as evaluator LLM)
│
├── data/
│   └── sample.csv      # Dataset with user_query, retrieved_context, generated_answer, expected_output
│
├── evaluation/
│   └── evaluator.py           # Main evaluation logic and metric definitions
│
├── models/
│   └── bedrock.py             # AWS Bedrock Claude 3 Haiku integration wrapper
│
├── utils/
│   ├── helpers.py             # Helper functions for data preprocessing
│   └── templates.py           # Custom prompt templates for contextual evaluation
│
├── notebooks/
│   └── RAG_Evaluation_Demo.ipynb  # Step-by-step demo notebook for evaluation flow
│
├── lambda/ # Productionised Lambda Codes used for real-time evaluation and updating chat history table for MTM Chatbot
│
├── main.py                   # Entry point for running evaluation locally
├── README.md
└── requirements.txt
```

## Setting Up
Option 1: Run via sagemaker notebook (Refer to Sample Evaluation DEmo.ipynb)

Option 2: Run locally
- Do ensure that your AWS credentials are configured using:
```
aws configure
```
- Do ensure that you have access to Bedrock Claude 3 Haiku

### 1. Using either a python environment with python 3.11/3.12:
```
pip install -r requirements.txt
```

### 2. Ensure that the dataset is formatted properly
Place the dataset (in csv) to be evaluated in /data/ folder, and rename it to sample.csv

### 3. Run the evaluation codes
```
python main.py
```