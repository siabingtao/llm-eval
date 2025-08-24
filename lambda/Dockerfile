FROM public.ecr.aws/lambda/python:3.12

# Copy your source code files
COPY non_tech_eval.py /var/task/
COPY non_tech_eval_accuracy.py /var/task/
COPY non_tech_eval_cost.py /var/task/
COPY non_tech_eval_responsiveness.py /var/task/
COPY tech_eval.py /var/task/
COPY tech_eval_answer_relevancy.py /var/task/
COPY tech_eval_contextual_relevancy.py /var/task/
COPY tech_eval_faithfulness.py /var/task/
COPY requirements.txt /var/task/

# Install dependencies
RUN pip install --no-cache-dir -r /var/task/requirements.txt

# Set the CMD to your Lambda handler
# CMD ["non_tech_eval.lambda_handler"]
