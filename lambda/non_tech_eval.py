from datetime import timedelta
import boto3
import json
import os
import ast
import pandas as pd

def store_back_to_db(df):
    # initialise dynamodb
    dynamodb = boto3.resource('dynamodb', region_name = 'ap-southeast-1')
    table_name = os.environ['AGG_EVAL_TABLE_NAME']
    table = dynamodb.Table(table_name)
    
    for _, row in df.iterrows():
        # should convert everything to be string
        item = row.to_dict()
        item['MetricType'] = "Non Tech"
        table.put_item(Item = item)
        print("Successfully stored")

lambda_client = boto3.client('lambda')

def lambda_handler(event, context):    
    # define today's and yesterday's date
    today = pd.Timestamp.today(tz='Asia/Singapore')
    today = pd.to_datetime(today.date())
    yesterday = today - timedelta(days = 1)

    responses = {}

    response = lambda_client.invoke(
            FunctionName=os.environ['ACCURACY']
        )
    responses['accuracy'] = json.loads(response['Payload'].read())['body']

    response = lambda_client.invoke(
            FunctionName=os.environ['COST']
        )
    responses['cost'] = json.loads(response['Payload'].read())['body']

    response = lambda_client.invoke(
            FunctionName=os.environ['RESPONSIVENESS']
        )
    responses['responsiveness'] = json.loads(response['Payload'].read())['body']

    # primary key in the new df should be yesterday's date
    df_to_store = pd.DataFrame({'Date': [yesterday.date()]})
    df_to_store['Date'] = df_to_store['Date'].astype('str')

    acc_res = ast.literal_eval(responses['accuracy'])
    df_to_store = pd.concat([df_to_store, pd.DataFrame([acc_res])], axis = 1)
    
    resp_res = ast.literal_eval(responses['responsiveness'])
    df_to_store = pd.concat([df_to_store, pd.DataFrame([resp_res])], axis = 1)

    cost_res = ast.literal_eval(responses['cost'])
    df_to_store = pd.concat([df_to_store, pd.DataFrame([cost_res])], axis = 1)

    # rename columns
    df_to_store.rename(columns = 
                        {'percent_of_thumbs_up': 'PercentThumbsUp',
                        'percent_of_thumbs_down': 'PercentThumbsDown',
                        'trend_thumbs_up': 'TrendThumbsUp',
                        'trend_thumbs_down': 'TrendThumbsDown',
                        'percent_of_unanswered': 'PercentUnanswered',
                        'trend_unanswered': 'TrendPercentUnanswered',
                        'top_ref_docs': 'TopRefDocuments',
                        'top_page_nos': 'TopRefPageNo',
                        'avg_rating': 'MeanRating',
                        'trend_avg_rating': 'TrendMeanRating',
                        
                        'avg_time_taken_complete': 'MeanTimeTakenComplete',
                        'med_time_taken_complete': 'MedianTimeTakenComplete',
                        'avg_time_taken_end_model_response': 'MeanTimeTakenEndModelResponse',
                        'med_time_taken_end_model_response': 'MedianTimeTakenEndModelResponse',
                        'trend_avg_time_taken': 'TrendMeanTimeTaken',
                        'percentile': 'PercentileDist',
                        'binned_time_taken': 'HistogramDist',
                        
                        'avg_cost': 'MeanCost', 
                        'total_cost': 'TotalCost',
                        'trend_input_cost': 'TrendMeanInputCost',
                        'trend_output_cost': 'TrendMeanOutputCost'})
        
    df_to_store = df_to_store.astype(str)
    store_back_to_db(df_to_store)

    return {
        'statusCode': 200, 
        'headers': {
                "Access-Control-Allow-Headers" : "Content-Type",
                "Access-Control-Allow-Origin": "*", 
                "Access-Control-Allow-Methods": "GET"
            }
        }