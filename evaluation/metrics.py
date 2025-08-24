from deepeval.metrics import AnswerRelevancyMetric, ContextualRelevancyMetric, FaithfulnessMetric, ContextualRecallMetric, ContextualPrecisionMetric, GEval
from .templates import CustomContextTemplate
from deepeval.test_case import LLMTestCaseParams

def get_metrics(evaluator_llm):
    return [
        AnswerRelevancyMetric(threshold=0.7, model=evaluator_llm, include_reason=True),
        ContextualRelevancyMetric(threshold=0.7, model=evaluator_llm, include_reason=True, evaluation_template=CustomContextTemplate),
        FaithfulnessMetric(threshold=0.7, model=evaluator_llm, include_reason=True),
        ContextualRecallMetric(threshold=0.7, model=evaluator_llm, include_reason=True),
        ContextualPrecisionMetric(threshold=0.7, model=evaluator_llm, include_reason=True),
        GEval(name="Factual Correctness", 
              evaluation_steps=[
                  "Check whether the facts in 'actual output' contradicts any facts in 'expected output'",
                  "You should also heavily penalize omission of detail",
                  "Vague language, or contradicting OPINIONS, are OK"],
              evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT], 
              model=evaluator_llm)
    ]

