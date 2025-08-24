import pandas as pd
import re, ast
from deepeval.test_case import LLMTestCase

def convert_str_to_list_for_context(value):
    try:
        processed_value = re.sub(r"Decimal\('([\d.]+)'\)", r"\1", value)
        return ast.literal_eval(processed_value)
    except Exception as e:
        print(f"Error processing value: {value} due to error: {e}")
        return None
    
def create_test_cases(df):
    return [
        LLMTestCase(
            input=row['user_query'],
            actual_output=row['generated_answer'],
            retrieval_context=row['retrieved_context'],
            expected_output=row['expected_output']
        )
        for _, row in df.iterrows()
    ]

def format_eval_output(res):
    overall_res = {}
    for test_case in res.test_results:
        row_res = {
            'input': test_case.input,
            'retrieved_context': test_case.retrieval_context,
            'generated_answer': test_case.actual_output,
            'expected_output': test_case.expected_output,
        }
        for i, metric_name in enumerate([
            'contextual_relevancy', 'faithfulness', 'answer_relevancy',
            'contextual_recall', 'contextual_precision', 'factual_correctness']):
            row_res[f'{metric_name}'] = test_case.metrics_data[i].score
            row_res[f'{metric_name}_reason'] = test_case.metrics_data[i].reason

        overall_res[test_case.name.split('test_case_')[1]] = row_res
    return pd.DataFrame(overall_res).T