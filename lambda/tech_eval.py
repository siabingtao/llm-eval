from datetime import timedelta
import boto3
import json
import os
import ast
import pandas as pd
from boto3.dynamodb.types import TypeDeserializer

def deserialize_item(item):
    deserializer = TypeDeserializer()
    # deserialise all items retrieved from DynamoDB: format, e.g. {'S': 'string'}, {'N': '123'}
    return {k: deserializer.deserialize(v) for k, v in item.items()}
    
def read_from_db():
    dynamodb = boto3.client('dynamodb')
    table_name = os.environ['CHAT_HIST_TABLE_NAME']
    paginator = dynamodb.get_paginator('scan')
    items = []
    # iterate through all pages
    for page in paginator.paginate(TableName = table_name):
        items.extend(page['Items'])
    deserialized_items = [deserialize_item(item) for item in items]
    return pd.DataFrame(deserialized_items)

def store_back_to_db(df):
    # initialise dynamodb
    dynamodb = boto3.resource('dynamodb', region_name = 'ap-southeast-1')
    table_name = os.environ['AGG_EVAL_TABLE_NAME']
    table = dynamodb.Table(table_name)
    
    for _, row in df.iterrows():
        # should convert everything to be string
        item = row.to_dict()
        item['MetricType'] = "Tech"
        table.put_item(Item = item)
        print("Successfully stored")

def cal_ans_rel(df):
    df_ans_rel = df[['time_stamp', 'answer_relevancy']].copy()
    # retrieve mean
    answer_relevancy_mean = round(df_ans_rel['answer_relevancy'].mean(), 3)
    # find trend over past 10 days
    df_ans_rel_trend = df_ans_rel.groupby(df_ans_rel['time_stamp'].dt.date).apply(lambda group: group['answer_relevancy'].mean()).reset_index(name = "Mean")
    df_ans_rel_trend['Mean'] = round(df_ans_rel_trend['Mean'], 3)
    df_ans_rel_trend['time_stamp'] = pd.to_datetime(df_ans_rel_trend['time_stamp'])
    df_ans_rel_trend['time_stamp'] = df_ans_rel_trend['time_stamp'].dt.date.astype('str')
    ans_rel_trend_output = format_output(df_ans_rel_trend)
    return answer_relevancy_mean, ans_rel_trend_output

def cal_cont_rel(df):
    df_cont_rel = df[['time_stamp', 'contextual_relevancy']].copy()
    # retrieve mean
    contextual_relevancy_mean = round(df_cont_rel['contextual_relevancy'].mean(), 3)
    # find trend over past 10 days
    df_cont_rel_trend = df_cont_rel.groupby(df_cont_rel['time_stamp'].dt.date).apply(lambda group: group['contextual_relevancy'].mean()).reset_index(name = "Mean")
    df_cont_rel_trend['Mean'] = round(df_cont_rel_trend['Mean'], 3)
    df_cont_rel_trend['time_stamp'] = pd.to_datetime(df_cont_rel_trend['time_stamp'])
    df_cont_rel_trend['time_stamp'] = df_cont_rel_trend['time_stamp'].dt.date.astype('str')
    context_rel_trend_output = format_output(df_cont_rel_trend)
    return contextual_relevancy_mean, context_rel_trend_output

def cal_faith(df):
    df_faith = df[['time_stamp', 'faithfulness']].copy()
    # retrieve mean
    faithfulness_mean = round(df_faith['faithfulness'].mean(), 3)
    # find trend over past 10 days
    df_faith_trend = df_faith.groupby(df_faith['time_stamp'].dt.date).apply(lambda group: group['faithfulness'].mean()).reset_index(name = "Mean")
    df_faith_trend['Mean'] = round(df_faith_trend['Mean'], 3)
    df_faith_trend['time_stamp'] = pd.to_datetime(df_faith_trend['time_stamp'])
    df_faith_trend['time_stamp'] = df_faith_trend['time_stamp'].dt.date.astype('str')
    faithfulness_trend_output = format_output(df_faith_trend)
    return faithfulness_mean, faithfulness_trend_output

def format_output(df):
    output = []
    for index, row in df.iterrows():
        output.append(dict(row))
    return output

def lambda_handler(event, context):
    # load in chat hist table
    df_res = read_from_db()
    df_res['time_stamp'] = pd.to_datetime(df_res['time_stamp'], format='mixed', utc = True)
    
    # define today's and yesterday's date
    today = pd.Timestamp.today(tz='Asia/Singapore')
    today = pd.to_datetime(today.date())
    yesterday = today - timedelta(days = 1)

    # if df_res['time_stamp'].max().date() == yesterday.date():
    df_to_store = pd.DataFrame({'Date': [yesterday.date()]})
    df_to_store['Date'] = df_to_store['Date'].astype('str')
    df_res['answer_relevancy'] = df_res['answer_relevancy'].astype('float')
    df_res['contextual_relevancy'] = df_res['contextual_relevancy'].astype('float')
    df_res['faithfulness'] = df_res['faithfulness'].astype('float')
    
    # filter out today's value in current chat history table
    today_utc = pd.Timestamp.today(tz = 'utc')
    today_utc = pd.to_datetime(today_utc.date(), utc = True)
    df_chat_hist = df_res[df_res['time_stamp'] < today_utc].copy()

    # retrieve the latest 10 uniqque dates (after excluding today)
    chat_hist_dates = df_chat_hist['time_stamp'].dt.date.sort_values().unique()[-10:].tolist()

    # filter the dataframe down to the last 10 unique dates
    df_generate_metrics = df_chat_hist[df_chat_hist['time_stamp'].dt.date.isin(chat_hist_dates)].copy()        

    # calculate aggregated tech metrics
    answer_relevancy_mean, ans_rel_trend_output = cal_ans_rel(df_generate_metrics)
    contextual_relevancy_mean, context_rel_trend_output = cal_cont_rel(df_generate_metrics)
    faithfulness_mean, faithfulness_trend_output = cal_faith(df_generate_metrics)

    # update df_to_store
    df_to_store['MeanAnswerRelevancy'] = str(answer_relevancy_mean)
    df_to_store['TrendMeanAnswerRelevancy'] = str(ans_rel_trend_output)
    df_to_store['MeanContextualRelevancy'] = str(contextual_relevancy_mean)
    df_to_store['TrendMeanContextualRelevancy'] = str(context_rel_trend_output)
    df_to_store['MeanFaithfulness'] = str(faithfulness_mean)
    df_to_store['TrendMeanFaithfulness'] = str(faithfulness_trend_output)
    
    store_back_to_db(df_to_store)
    print("Metrics updated in AggEal table..")

    return {
        'statusCode': 200, 
        'headers': {
                "Access-Control-Allow-Headers" : "Content-Type",
                "Access-Control-Allow-Origin": "*", 
                "Access-Control-Allow-Methods": "GET"
            }
        }
