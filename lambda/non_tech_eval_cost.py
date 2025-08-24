import json
import boto3
import pandas as pd
import os
from boto3.dynamodb.types import TypeDeserializer

# define helper functions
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

def format_output(df):
    output = []
    for index, row in df.iterrows():
        output.append(dict(row))
    return output

def round_to_sig_fig_format(num, sig_figs):
    return float(f"{num:.{sig_figs - 1}e}")

def cal_cost_value(df):
    df['total_cost'] = df['model_usage'].apply(lambda x: float(x['cost_metrics']['chat_cost']) + float(x['cost_metrics']['evaluate_cost']) + float(x['cost_metrics']['rephraser_cost']))
    avg_cost, total_cost = df['total_cost'].mean(), df['total_cost'].sum()
    avg_cost = round_to_sig_fig_format(avg_cost, 3)
    total_cost = round_to_sig_fig_format(total_cost, 3)  

    return avg_cost, total_cost

def cal_cost_trend(df):
    df['input_token_cost'] = df['model_usage'].apply(lambda x: x['token_metrics']['chat_in'] + x['token_metrics']['evaluate_in'] + x['token_metrics']['rephraser_in'])
    df['output_token_cost'] = df['model_usage'].apply(lambda x: x['token_metrics']['chat_out'] + x['token_metrics']['evaluate_out'] + x['token_metrics']['rephraser_out'])
    '''
    retrieve avg cost for each date (split by input cost and output cost)
    '''
    # input cost
    df_avg_cost_trend_input = df.groupby(df['time_stamp'].dt.date)['input_token_cost'].mean().reset_index(name = 'avg_input_cost')
    df_avg_cost_trend_input['avg_input_cost'] = df_avg_cost_trend_input['avg_input_cost'].apply(lambda x: round_to_sig_fig_format(x, 3))
    df_avg_cost_trend_input['time_stamp'] = pd.to_datetime(df_avg_cost_trend_input['time_stamp'])
    df_avg_cost_trend_input['time_stamp'] = df_avg_cost_trend_input['time_stamp'].dt.date.astype('str')

    # output cost
    df_avg_cost_trend_output = df.groupby(df['time_stamp'].dt.date)['output_token_cost'].mean().reset_index(name = 'avg_output_cost')
    df_avg_cost_trend_output['avg_output_cost'] = df_avg_cost_trend_output['avg_output_cost'].apply(lambda x: round_to_sig_fig_format(x, 3))
    df_avg_cost_trend_output['time_stamp'] = pd.to_datetime(df_avg_cost_trend_output['time_stamp'])
    df_avg_cost_trend_output['time_stamp'] = df_avg_cost_trend_output['time_stamp'].dt.date.astype('str')
    
    # format output
    avg_input_cost_trend_output = format_output(df_avg_cost_trend_input)    
    avg_output_cost_trend_output = format_output(df_avg_cost_trend_output)

    return avg_input_cost_trend_output, avg_output_cost_trend_output

def lambda_handler(event, context):
    # load chat hist table
    df_res = read_from_db()

    # extract the LATEST 10 unique dates
    df_res['time_stamp'] = pd.to_datetime(df_res['time_stamp'], format='mixed', utc = True)

    # define today's date
    today = pd.Timestamp.today(tz = "utc")
    today = pd.to_datetime(today.date(), utc=True)

    # filter out today's value in current chat history table
    df_res = df_res[df_res['time_stamp'] < today].copy()

    # retrieve the latest 10 unique dates (after excluding today)
    latest_10_days_w_queries = df_res['time_stamp'].dt.date.sort_values().unique()[-10:].tolist()
    df_res_ = df_res[df_res['time_stamp'].dt.date.isin(latest_10_days_w_queries)].copy()

    # 1. average cost per query and total cost for the past X days
    avg_cost, total_cost =  cal_cost_value(df_res_.copy())

    # 2. Trend of average token cost over the past X days
    # retrieve input token cost and output token cost (will be better for Nic to calculate this on his backend? if not nvm i can do it here too)
    avg_input_cost_trend_output, avg_output_cost_trend_output = cal_cost_trend(df_res_.copy())


    cost_metrics = {
        'avg_cost': avg_cost,
        'total_cost': total_cost,
        'trend_input_cost': avg_input_cost_trend_output,
        'trend_output_cost': avg_output_cost_trend_output
    }
    print(cost_metrics)
    
    cost_metrics = {
        'avg_cost': avg_cost,
        'total_cost': total_cost,
        'trend_input_cost': avg_input_cost_trend_output,
        'trend_output_cost': avg_output_cost_trend_output
    }
    
    return {
        'statusCode': 200,
        'body': json.dumps(cost_metrics)
    }
