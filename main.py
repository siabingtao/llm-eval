import pandas as pd
from langchain_community.chat_models import BedrockChat
from config import MODEL_CONFIG
from models.bedrock import AWSBedrock
from evaluation.evaluator import llm_eval
from utils.helpers import convert_str_to_list_for_context


if __name__ == "__main__":
    df_uat = pd.read_csv("data/sample.csv")
    df_uat['retrieved_context'] = df_uat['retrieved_context'].apply(convert_str_to_list_for_context)

    chat_model = BedrockChat(
        region_name=MODEL_CONFIG["region_name"],
        model_id=MODEL_CONFIG["model_id"],
        model_kwargs=MODEL_CONFIG["model_kwargs"]
    )

    aws_bedrock = AWSBedrock(model=chat_model)
    test_res = llm_eval(df_uat, evaluator_llm=aws_bedrock)
    test_res.to_csv("data/eval_results.csv", index=False)