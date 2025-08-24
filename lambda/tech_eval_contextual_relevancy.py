import json
import boto3
import pandas as pd
import os
from langchain_community.chat_models import BedrockChat
from langchain_core.output_parsers.pydantic import PydanticOutputParser
from langchain_core.prompts.prompt import PromptTemplate
from pydantic import BaseModel

# disable deepeval telemetry
os.environ["DEEPEVAL_DISABLE_TELEMETRY"] = "true"
os.environ['DEEPEVAL_TELEMETRY_OPT_OUT'] = "YES"


from deepeval import evaluate
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRelevancyMetric
from deepeval.metrics.contextual_relevancy import ContextualRelevancyTemplate


'''
Helper functions:
1. Extract retrieved contexts from chat history table to perform DeepEval Evaluation
2. Create test cases for deepeval eval function
3. Store back rows into chat history table via an Update function
4. To format output from deepeval evaluation function 
5. To format output for frontend to visualise trends in the form of line charts
'''
def extract_context(row):
    if (type(row) == dict) & (row!={}):
        return [context for context in row.keys()]
    else:
        return []

def create_test_cases(df):
    test_cases = []
    for _, row in df.iterrows():
        test_case = LLMTestCase(input = row['user_query'],
                                actual_output = row['generated_answer'],
                                retrieval_context = row['retrieved_contexts'])
        test_cases.append(test_case)
    
    return test_cases

def update_chat_hist_with_rag_metrics(df, metric):
    # ensure that time format is aligned with dynamoDB time format
    # df['time_stamp'] = df['time_stamp'].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    # initialise dynamodb client to perform update
    dynamodb = boto3.client("dynamodb")
    table_name = os.environ['CHAT_HIST_TABLE_NAME']
    for _, row in df.iterrows():
        # define partition and sort key
        partition_key = row['session_id']
        sort_key = row['time_stamp'] # rmb to format time properly (needs to be same as dynamoDB)
        cols_to_store = [metric]
        
        # create update expression
        update_expression = "SET " + ", ".join([f"{col} = :{col}" for col in cols_to_store])
        expression_attribute_values = {f":{col}": {"S": str(row[col])} for col in cols_to_store}

        # perform update
        response = dynamodb.update_item(
            TableName = table_name,
            Key = {
                "session_id": {"S": partition_key},
                "time_stamp": {"S": sort_key}
            },
            UpdateExpression = update_expression,
            ExpressionAttributeValues = expression_attribute_values
        )
        print(response)

def format_eval_output(res, metric):
    overall_res = {}
    for test_case in res.test_results:
        row_res = {}
        row_res['input'] = test_case.input
        row_res['retrieved_context'] = test_case.retrieval_context
        row_res['generated_answer'] = test_case.actual_output
        row_res[metric] = test_case.metrics_data[0].score
        overall_res[test_case.name.split('test_case_')[1]] = row_res
    return pd.DataFrame(overall_res).T

def format_output(df):
    output = []
    for index, row in df.iterrows():
        output.append(dict(row))
    return output

# define evaluator LLM
class AWSBedrock(DeepEvalBaseLLM):
    def __init__(self, model):
        self.model = model

    def load_model(self):
        return self.model

    def generate(self, prompt: str, schema: BaseModel) -> BaseModel:
        parser = PydanticOutputParser(pydantic_object=schema)

        # will be good to revise the prompt template to see if it affects anything
        prompt_template = PromptTemplate(
            template = """
            Respond to the following prompt:
            
            {query}

            Your response must strictly adhere to this JSON format:
            {format_instructions}

            Ensure your response is a valid JSON object. Do not include any text outside the JSON structure.

            Response:
            """,
            input_variables=["query"],
            partial_variables={"format_instructions": parser.get_format_instructions()}
        )
        
        formatted_prompt = prompt_template.format(query=prompt)
        response = self.model.invoke(formatted_prompt)

        if hasattr(response, 'content'):
            response_text = response.content
        else:
            response_text = str(response)

        # attempt to parse output
        try:
            json_result = json.loads(response_text)
            return schema(**json_result)
        except json.JSONDecodeError:
            # if parse fails, attempt to extract JSON from response
            try:
                json_start = response_text.index('{')
                json_end = response_text.rindex('}') + 1
                json_str = response_text[json_start:json_end]
                json_result = json.loads(json_str)
                return schema(**json_result)
            except (ValueError, json.JSONDecodeError):
                raise ValueError(f"Failed to parse valid JSON from the model response: {response_text}")
    
    async def a_generate(self, prompt: str, schema: BaseModel) -> BaseModel:
        # chat_model = self.load_model()
        # res = await chat_model.ainvoke(prompt)
        return self.generate(prompt, schema)
        # return res.content
        
    def get_model_name(self):
        return "AWS Bedrock Claude 3 Haiku Model"

# create custom LLM evaluator (can either use ChatBedrock from langchain_aws or BedrockChat from langchain_community)
custom_bedrock_model = BedrockChat(
    region_name="ap-southeast-1", # "us-west-2"
    model_id="anthropic.claude-3-haiku-20240307-v1:0", # anthropic.claude-v2" or "anthropic.claude-3-haiku-20240307-v1:0"
    model_kwargs={"temperature": 0.0} # lower temperature to increase the chances of reproducibility
)

'''
Re-define custom prompt templates for contextual relevancy metric to enforce correct output format
'''
class CustomContextTemplate(ContextualRelevancyTemplate):
    @staticmethod
    def generate_verdicts(input: str, context: str):
        return f"""Based on the input and context, please generate a JSON object to indicate whether each statement found in the context is relevant to the provided input. The JSON will be a list of 'verdicts', with 2 mandatory fields: 'verdict' and 'statement', and 1 optional field: 'reason'.
You should first extract statements found in the context, which are high level information found in the context, before deciding on a verdict and optionally a reason for each statement.
The 'verdict' key should STRICTLY be either 'yes' or 'no', and states whether the statement is relevant to the input.
Provide a 'reason' ONLY IF verdict is no. You MUST quote the irrelevant parts of the statement to back up your reason.
Avoid providing single quotation marks in the values, and only provide up to a maximum of 8 statements.

**
IMPORTANT: Please make sure to only return in JSON format.
Example Context: "Einstein won the Nobel Prize for his discovery of the photoelectric effect. He won the Nobel Prize in 1968. There was a cat."
Example Input: "What were some of Einstein's achievements?"

Example:
{{
    "verdicts": [
        {{
            "verdict": "yes",
            "statement": "Einstein won the Nobel Prize for his discovery of the photoelectric effect in 1968",
        }},
        {{
            "verdict": "no",
            "statement": "There was a cat.",
            "reason": "The retrieval context contained the information 'There was a cat' when it has nothing to do with Einstein's achievements."
        }}
    ]
}}
**

Input:
{input}

Context:
{context}

JSON:
"""

def lambda_handler(event, context):
    table_items = {
        'session_id': [],
        'time_stamp': [],
        'user_query': [],
        'evaluated_context': [],
        'generated_answer': []
    }

    for record in event['Records']:
        item = json.loads(record['body'])
        table_items['session_id'].append(item['session_id'])
        table_items['time_stamp'].append(item['time_stamp'])
        table_items['user_query'].append(item['query'])
        table_items['evaluated_context'].append(item['evaluated_context'])
        table_items['generated_answer'].append(item['model_response'])
    
    df_chat_hist = pd.DataFrame(table_items)
    df_chat_hist['retrieved_contexts'] = df_chat_hist['evaluated_context'].apply(extract_context)

    # perform evaluation
    aws_bedrock = AWSBedrock(model = custom_bedrock_model)
    context_rel_metric = ContextualRelevancyMetric(threshold = 0.7, model = aws_bedrock, include_reason = False, evaluation_template = CustomContextTemplate)

    '''
    Hard code Contextual Relevancy metrics:
    1. Context Rel = 1 if retrieved context is empty + fallback response generated (assume it is an irrelevant qns)
    '''
    df_chat_hist.loc[(df_chat_hist['retrieved_contexts'].str.len() == 0) & ((df_chat_hist['generated_answer'].str.contains('There is not enough', case=False)) | (df_chat_hist['generated_answer'].str.contains('Unfortunately', case=False)) | (df_chat_hist['generated_answer'].str.contains('I do not have', case=False))), 'contextual_relevancy'] = 1
    # df_chat_hist.loc[(df_chat_hist['retrieved_contexts'].str.len() == 0) & ((df_chat_hist['generated_answer'].str.contains('There is not enough', case=False)) | (df_chat_hist['generated_answer'].str.contains('Unfortunately', case=False)) | (df_chat_hist['generated_answer'].str.contains('I do not have', case=False))), 'answer_relevancy'] = 1

    df_to_eval = df_chat_hist[df_chat_hist['contextual_relevancy'].isnull()].copy()
    df_to_eval.drop(columns = ['contextual_relevancy'], inplace = True)
    appended_test_cases = create_test_cases(df_to_eval)
    eval_res = evaluate(test_cases = appended_test_cases, metrics = [context_rel_metric], write_cache = False)
    
    # format output + merge evaluation metrics back into chat hist table
    df_eval_res = format_eval_output(eval_res, 'contextual_relevancy')
    
    # merge deepeval eval back to original chat history dataframe
    df_deepeval_eval = pd.concat([df_to_eval.reset_index(drop=True), df_eval_res[['contextual_relevancy']].reset_index(drop=True)], axis = 1)

    # merge evaluated results back into df_uneval
    df_hard_coded = df_chat_hist[df_chat_hist['contextual_relevancy'].notnull()].copy()
    df_evaluated = pd.concat([df_hard_coded, df_deepeval_eval]).reset_index(drop=True)
    
    # store the evaluated results back into chat history table
    update_chat_hist_with_rag_metrics(df_evaluated, 'contextual_relevancy')
    print("Updated metric stored back to dynamoDB chat hist table")

    # else:
    #     print("No new queries from the previous day. No need to update chat hist table..")

    return {
        'statusCode': 200, 
        'headers': {
                "Access-Control-Allow-Headers" : "Content-Type",
                "Access-Control-Allow-Origin": "*", 
                "Access-Control-Allow-Methods": "GET"
            }
        }
