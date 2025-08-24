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

def extract_ref_doc(row):
    if (type(row) == dict) & (row!= {}):
        return [row[context]['file'] for context in row.keys()]
    else:
        return "No reference document"

def extract_page_no(row):
    extracted_source_pages = []
    if (type(row) == dict) & (row != {}):
        for _, metadata in row.items():
            file_name = metadata.get("file")
            if "page" in metadata:
                extracted_source_pages.append(f"{file_name}, page {metadata['page']}")
            else:
                pages = metadata['pages']
                extracted_source_pages.extend([f"{file_name}, page {page}" for page in pages])
        return extracted_source_pages
    else:
        return "No page number"

def format_output(df):
    output = []
    for index, row in df.iterrows():
        output.append(dict(row))
    return output

def unwrap_column(col):
    unwrapped = []
    for obj in col: # obj = reference document/page no
        if isinstance(obj, list):
            unwrapped.extend(obj)
        else: # No reference document/page no
            unwrapped.append(obj)
    return unwrapped

def cal_unanswered_question(df):
    no_of_unanswered = df[(df['model_response'].str.contains("There is not enough",case=False)) |
                          (df['model_response'].str.contains("Unfortunately",case=False)) |
                          (df['model_response'].str.contains("I do not have",case=False))].shape[0]
    no_of_response = df.shape[0]
    percent_of_unanswered = round(no_of_unanswered/no_of_response * 100, 3)

    return percent_of_unanswered

def cal_trend_unanswered(df):
    # df_unanswered_trend = df.groupby(df['time_stamp'].dt.date).apply(lambda group: group['model_response'].str.contains("There is not enough", case = False).fillna(True).sum() / len(group) * 100).reset_index(name = "Percentage")
    df_unanswered_trend = df.groupby(df['time_stamp'].dt.date).apply(lambda group: ((group['model_response'].str.contains("There is not enough", case = False)) | (group['model_response'].str.contains("Unfortunately", case = False)) | (group['model_response'].str.contains("I do not have", case = False))).sum() / len(group) * 100).reset_index(name = "Percentage")
    df_unanswered_trend['Percentage'] = round(df_unanswered_trend['Percentage'], 1)
    df_unanswered_trend['time_stamp'] = pd.to_datetime(df_unanswered_trend['time_stamp'])
    df_unanswered_trend['time_stamp'] = df_unanswered_trend['time_stamp'].dt.date.astype('str')
    unanswered_trend_output = format_output(df_unanswered_trend)
    
    return unanswered_trend_output

def cal_top_ref_docs(df):
    df['source_doc'] = df['evaluated_context'].apply(extract_ref_doc)
    # unwrap/flatten
    all_retrieved_docs = unwrap_column(df['source_doc'])
    # create a new dataframe from the list containing all of the retrieved docs
    df_ref_docs = pd.DataFrame(all_retrieved_docs, columns = ['source_doc'])
    df_ref_docs = df_ref_docs[df_ref_docs['source_doc'] != 'No reference document'].copy()
    df_ref_docs_count = df_ref_docs['source_doc'].value_counts().reset_index()
    # format output
    top_ref_docs_output = format_output(df_ref_docs_count)

    return top_ref_docs_output

def cal_top_ref_page(df):
    df['source_page_no'] = df['evaluated_context'].apply(extract_page_no)
    # unwrap/flatten column into a list
    all_retrieved_page_no = unwrap_column(df['source_page_no'])
    # create a new dataframe from the list containing all of the retrieved docs
    df_ref_page = pd.DataFrame(all_retrieved_page_no, columns = ['source_page_no'])
    df_ref_page = df_ref_page[df_ref_page['source_page_no'] != 'No page number'].copy()
    df_ref_page_count = df_ref_page['source_page_no'].value_counts().reset_index()
    # format output
    top_ref_page_no_output = format_output(df_ref_page_count)

    return top_ref_page_no_output

def cal_human_thumbs_eval(df):
    thumbs_df = df[df['question_answered'].notna()][['question_answered', 'time_stamp']]
    
    percentages_thumbs = round(thumbs_df['question_answered'].value_counts(normalize=True) * 100, 3)
    percent_of_thumbs_down = percentages_thumbs['no']
    percent_of_thumbs_up = percentages_thumbs['yes']
    
    # Count per day and question status
    thumbs_df['time_stamp'] = thumbs_df['time_stamp'].apply(lambda x: x.date())
    
    thumbs_df['time_stamp'] = thumbs_df['time_stamp'].astype(str)
    count_df = thumbs_df.groupby(['time_stamp', 'question_answered']).size().unstack(fill_value=0)
    
    percentage_df = count_df.div(count_df.sum(axis=1), axis=0) * 100
    
    thumbs_down_trend = [{"time_stamp": row, "Percentage": column['no']} for row, column in percentage_df.iterrows()]
    thumbs_up_trend = [{"time_stamp": row, "Percentage": column['yes']} for row, column in percentage_df.iterrows()]

    return percent_of_thumbs_down, percent_of_thumbs_up, thumbs_down_trend, thumbs_up_trend

def cal_rating(df):
    ratings_df = df[df['rating'].notna()][['rating', 'time_stamp', 'chat_group_ts_start', 'session_id']]

    # calc mean rating
    ratings_df['time_stamp'] = ratings_df['time_stamp'].apply(lambda x: x.date()).astype('str')
    mean_rating = round(ratings_df.drop_duplicates('session_id')['rating'].mean(), 3)
    
    # calc trend mean rating
    trend_df = ratings_df.drop_duplicates('session_id').groupby('time_stamp')['rating'].mean().reset_index()
    trend_df['rating'] = round(trend_df['rating'], 3)
    avg_rating_trend_output = format_output(trend_df)
    
    return mean_rating, avg_rating_trend_output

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

    # 1. Calculate the % of unanswered questions over the past X days
    # retrieve generated answers from History
    percent_of_unanswered = cal_unanswered_question(df_res_.copy())


    # 2. Calculate the trend of unanswered questions over the past X days
    # for each day, calculate the % of unanswered questions
    unanswered_trend_output = cal_trend_unanswered(df_res_.copy())

    # 3. KIV - topic modelling eval for future release

    # 4. Calculate top referenced doc/page no. over the last X days
    # use helper function to retrieve all the referenced documents
    top_ref_docs_output = cal_top_ref_docs(df_res_.copy())

    # 5. Top referenced page number
    # retrieve the page number from each Q&A pair
    top_ref_page_no_output = cal_top_ref_page(df_res_.copy())

    # 6. Human Eval Metrics - Calc % of human evaluated metrics (thumbs up, rating etc)
    percent_of_thumbs_down, percent_of_thumbs_up, thumbs_down_trend, thumbs_up_trend = cal_human_thumbs_eval(df_res_.copy())
    avg_rating, trend_avg_rating = cal_rating(df_res_.copy())

    # consolidate all the metrics into dict
    accuracy_metrics = {
        'percent_of_thumbs_up': percent_of_thumbs_up,
        'percent_of_thumbs_down': percent_of_thumbs_down,
        'trend_thumbs_up': thumbs_up_trend,
        'trend_thumbs_down': thumbs_down_trend,
        'percent_of_unanswered': percent_of_unanswered,
        'trend_unanswered': unanswered_trend_output,
        # 'top_topics': top_topics_output,
        'top_ref_docs': top_ref_docs_output,
        'top_page_nos': top_ref_page_no_output,
        'avg_rating': avg_rating,
        'trend_avg_rating': trend_avg_rating
    }
    print(accuracy_metrics)
    return {
        'statusCode': 200,
        'body': json.dumps(accuracy_metrics)
    }
