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

def cal_avg_time_taken(df, mode, complete=True):
    if complete:
        df['time_taken'] = df['model_usage'].apply(lambda x: x['time_metrics']['total_time_complete_flow'])
    else:
        df['time_taken'] = df['model_usage'].apply(lambda x: x['time_metrics']['total_time_complete_response'])
    
    # convert to float for calculation
    df['time_taken'] = df['time_taken'].astype('float')
    if mode == 'median':
        return round(df['time_taken'].median(), 1)
    elif mode == 'mean':
        return round(df['time_taken'].mean(), 1)
    elif mode == 'max':
        return round(df['time_taken'].max(), 1)

def cal_avg_time_trend(df):
    df['time_taken'] = df['model_usage'].apply(lambda x: x['time_metrics']['total_time_complete_flow'])
    temp = df[['time_stamp', 'time_taken']].copy()
    temp['time_stamp'] = temp['time_stamp'].apply(lambda x: x.date()).astype('str')
    temp['time_taken'] = temp['time_taken'].astype('float')
    
    trend_df = temp.groupby("time_stamp").mean().reset_index()
    trend_df['time_taken'] = trend_df['time_taken'].round(3)
    
    avg_time_trend_output =  format_output(trend_df)

    return avg_time_trend_output

def cal_avg_time_distribution(df):
    percentiles = [0.25, 0.5, 0.75, 0.9]
    df['time_taken'] = df['model_usage'].apply(lambda x: x['time_metrics']['total_time_complete_flow']).astype("float")
    df_percentiles = df['time_taken'].quantile(percentiles).reset_index()
    df_percentiles.rename(columns = {'index': 'percentile'}, inplace = True)
    df_percentiles['time_taken'] = round(df_percentiles['time_taken'], 1)
    # format output
    percentile_output = format_output(df_percentiles)
    # format histogram output (bin the data)
    max_time_taken = df['time_taken'].max()
    df['binned_time'] = pd.cut(df['time_taken'],
                                bins = range(0, int(max_time_taken + 2)), right = False)
    df_histo = df['binned_time'].value_counts().reset_index()
    df_histo.sort_values('binned_time', inplace = True)
    df_histo['binned_time'] = df_histo['binned_time'].astype('str')
    # format output
    histo_output = format_output(df_histo)

    return percentile_output, histo_output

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

    # 1. Average/median time taken to generate response in the last X days
    avg_time_taken_complete = cal_avg_time_taken(df_res_.copy(), "mean")
    avg_time_taken_end_model_response = cal_avg_time_taken(df_res_.copy(), "mean", complete=False)

    median_time_taken_complete = cal_avg_time_taken(df_res_.copy(), "median")
    median_time_taken_end_model_response = cal_avg_time_taken(df_res_.copy(), "median", complete=False)

    # 2. Trend of average time taken to generate response in the last X days
    avg_time_trend_output = cal_avg_time_trend(df_res_)

    # # 3. Response time distribution in the past X days
    percentile_output, histo_output = cal_avg_time_distribution(df_res_)

    responsiveness_metrics = {
        'avg_time_taken_complete': avg_time_taken_complete,
        'med_time_taken_complete': median_time_taken_complete,
        'avg_time_taken_end_model_response': avg_time_taken_end_model_response,
        'med_time_taken_end_model_response': median_time_taken_end_model_response,
        'trend_avg_time_taken': avg_time_trend_output,
        'percentile': percentile_output,
        'binned_time_taken': histo_output
        }
    print(responsiveness_metrics)

    return {
        'statusCode': 200,
        'body': json.dumps(responsiveness_metrics)
    }
