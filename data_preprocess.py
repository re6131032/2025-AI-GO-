import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pickle

def load_data(path):
    # read the data
    print('load data...')
    df = pd.read_csv(path)
    df = df.drop(columns='ID')
    print(f'初始數據筆數:{len(df)}')
    print(f'初始數features數:{len(df.columns)}')
    return df

def drop_na(df):
    print('drop columns with too much na...')
    threshold = 15  # 如果na比例超過20%就全丟
    to_drop_col = [col for col in df.columns if df[col].isna().sum()/len(df)*100 > threshold] 
    print('dropped columns:{to_drop_col}')
    df = df.drop(columns=to_drop_col)
    print(f'number of drop columns:{len(to_drop_col)}')
    print(f'ratio of drop columns:{len(to_drop_col)/len(df.columns):.2f}')
    return df

def split_data(df):
    print('splitting data...')
    test_size = 0.2
    X = df.iloc[:,:-1]
    y = df['飆股']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    print(f'訓練集筆數:{len(y_train)}')
    print(f'驗證集筆數:{len(y_test)}')
    return X_train, X_test, y_train, y_test

def fill_na(X_train, X_test):
    # fill the na(暫時用均值)
    print('filling na...')
    fill_value = X_train.mean()
    X_train, X_test = X_train.fillna(fill_value), X_test.fillna(fill_value)
    return X_train, X_test

def normalization(X_train, X_test):
    print('normalizing data...')
    scaler = StandardScaler()
    scaler.fit_transform(X_train)
    scaler.transform(X_test)
    return X_train, X_test, scaler

def concate_data(X_train, y_train, X_test, y_test):
    # concate
    print('concate data...')
    trainingset = pd.concat([X_train, y_train], axis=1)
    validationset = pd.concat([X_test, y_test], axis=1)
    return trainingset, validationset

def data_preprocess(path):
    print('data preprocessing...')
    df = load_data(path)
    df = drop_na(df)
    X_train, X_test, y_train, y_test = split_data(df)
    X_train, X_test, scaler = normalization(X_train, X_test)
    # X_train, X_test = fill_na(X_train, X_test)
    trainingset, validationset = concate_data(X_train, y_train, X_test, y_test)
    return trainingset, validationset, scaler 


if __name__ == '__main__':

    working_path = os.getcwd()
    load_path = working_path+'/38_Traning_Data_Set/training.csv'
    save_path = working_path+'/Preprocessed_Data'
    os.makedirs(save_path, exist_ok=True)
    print('start preprocessing')
    train_data, val_data, scaler = data_preprocess(load_path)
    print('preprocessing done!')
    train_data.to_csv(save_path+'/train_data.csv')
    val_data.to_csv(save_path+'/val_data.csv')
    with open(save_path + '/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)