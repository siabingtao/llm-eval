from deepeval import evaluate
from .metrics import get_metrics
from utils.helpers import create_test_cases, format_eval_output

def llm_eval(df, evaluator_llm):
    metrics = get_metrics(evaluator_llm)
    test_cases = create_test_cases(df)
    eval_res = evaluate(test_cases=test_cases, metrics=metrics, write_cache=False)
    return format_eval_output(eval_res)