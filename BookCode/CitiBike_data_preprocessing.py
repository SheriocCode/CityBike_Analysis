import numpy as np
import pandas as pd
import os
import multiprocessing as mul
import time
import warnings
warnings.filterwarnings('ignore')

# data_path与bike_bike可根据自身电脑数据集存储路径进行相应更改
# data_path = 'E:/CodingDocument/Pycharm/STMultiFlow/DataPreprocessing/DataSet/raw/Bike/'
data_path = r'E:\Desktop\traffic_data\5_bike\BookCode\Dataset\NYC_Citybike\2015'
# bike_path = 'E:/CodingDocument/Pycharm/STMultiFlow/DataPreprocessing/DataSet/raw/Bike/'
bike_path = r'E:\Desktop\traffic_data\5_bike\BookCode\Dataset\NYC_Citybike\2015'
INTERVAL_NUM = 32
LNG_START = -74.02
LNG_STOP = -73.95
LNG_INTERVAL = abs(LNG_STOP - LNG_START) / INTERVAL_NUM
LAT_START = 40.67
LAT_STOP = 40.77
LAT_INTERVAL = abs(LAT_STOP - LAT_START) / INTERVAL_NUM


def geo_to_grid(geo):
    lat, lng = geo[0], geo[1]
    if (lat > LAT_STOP
            or lat < LAT_START
            or lng > LNG_STOP
            or lng < LNG_START
    ):
        return -1
    lng_ind = int(np.floor((lng - LNG_START) / LNG_INTERVAL))
    lat_ind = int(np.floor((lat - LAT_START) / LAT_INTERVAL))
    return lng_ind, lat_ind


def bike_get_day_hour(x):  
    time_list = x.split(' ')
    date_str = time_list[0]   
    date_list = date_str.split('/') 
    time_str = time_list[1]
    day = int(date_list[1])
    hour = int(time_str.split(':')[0]) 
    return day, hour 


def bike_stat(date_str):
    tl = []
    tl.append(time.time())
    df = pd.read_csv(data_path + '{}-citibike-tripdata.csv'.format(date_str), sep=',')
    tl.append(time.time())
    print('%s Data loaded in %.2fsec' %(date_str, (tl[-1]-tl[-2])))

    df_columns = [
        'starttime', 'stoptime',
        'start station longitude','start station latitude',
        'end station longitude', 'end station latitude'
    ]
    new_col_name = [
        'pick_up_time', 'drop_off_time',
        'pick_up_lon', 'pick_up_lat',
        'drop_off_lon', 'drop_off_lat'
    ]

    df = df.loc[:,df_columns]
    df.columns = new_col_name
    df_main = df[
        (LNG_START<df.pick_up_lon) & (df.pick_up_lon < LNG_STOP)
        & (LAT_START<df.pick_up_lat) & (df.pick_up_lat < LAT_STOP)
        & (LNG_START<df.drop_off_lon) & (df.drop_off_lon < LNG_STOP)
        & (LAT_START<df.drop_off_lat) & (df.drop_off_lat < LAT_STOP)
        ]


    df_main.pick_up_time = df_main.pick_up_time.apply(str)
    df_main.drop_off_time = df_main.drop_off_time.apply(str)
    with mul.Pool(48) as pool:
        pick_up_array = np.array(list(pool.map(bike_get_day_hour, df_main.pick_up_time)))
        drop_off_array = np.array(list(pool.map(bike_get_day_hour, df_main.drop_off_time)))
        start_grid_array = np.array(list(pool.map(geo_to_grid, df_main.loc[:, ["pick_up_lat", "pick_up_lon"]].values)))
        end_grid_array = np.array(list(pool.map(geo_to_grid, df_main.loc[:, ["drop_off_lat", "drop_off_lon"]].values)))
    tl.append(time.time())
    print('Get %s Using %.2f min' % (date_str, (tl[-1]-tl[-2])/60))
    df_main['start_x'] = start_grid_array[:, 0]
    df_main['start_y'] = start_grid_array[:, 1]
    df_main['end_x'] = end_grid_array[:, 0]
    df_main['end_y'] = end_grid_array[:, 1]
    df_main['start_day'] = pick_up_array[:, 0]
    df_main['start_hour'] = pick_up_array[:, 1]
    df_main['end_day'] = drop_off_array[:, 0]
    df_main['end_hour'] = drop_off_array[:, 1]

    start_g = df_main.groupby(['start_day','start_hour', 'start_x', 'start_y'])
    end_g = df_main.groupby(['end_day','end_hour', 'end_x', 'end_y'])
    start_count = start_g.agg('count').reset_index()
    end_count = end_g.agg('count').reset_index()
    print(date_str, 'have {} days which contains {} hours'.format(max(df_main.start_day), max(df_main.start_hour) + 1))
    flow_array = np.zeros((max(df_main.start_day), max(df_main.start_hour) + 1, INTERVAL_NUM, INTERVAL_NUM, 2))
    for row in start_count.iterrows():
        x_vle = row[1]['start_x']
        y_vle = row[1]['start_y']
        day = row[1]['start_day']-1
        hour = row[1]['start_hour']
        times = row[1]['end_day']
        try:
            flow_array[day, hour, x_vle, y_vle, 0] = times
        except:
            print(row[1])
    for row in end_count.iterrows():
        x_vle = row[1]['end_x']
        y_vle = row[1]['end_y']
        day = row[1]['end_day']-1
        hour = row[1]['end_hour']
        times = row[1]['start_day']
        try:
            flow_array[day, hour, x_vle, y_vle, 1] = times
        except:
            print(row[1])
    flow_array.tofile('./Data/CitiBike/' +'bike_%s' % date_str)
    print('%s Finished %.2f min' % (date_str, (tl[-1] - tl[-2]) / 60))
    print('*'*100)


def bike_count():
    global INTERVAL_NUM, LNG_START, LNG_STOP, LNG_INTERVAL
    global LAT_START, LAT_STOP, LAT_INTERVAL
    global data_path, taxi_path
    # data_path = 'E:/CodingDocument/Pycharm/STMultiFlow/DataPreprocessing/DataSet/raw/Bike/'
    # taxi_path = 'E:/CodingDocument/Pycharm/STMultiFlow/DataPreprocessing/DataSet/raw/Bike/'
    data_path = r'E:\Desktop\traffic_data\5_bike\BookCode\Dataset\NYC_Citybike\2015'
    taxi_path = r'E:\Desktop\traffic_data\5_bike\BookCode\Dataset\NYC_Citybike\2015'
    # taxi lng/lat
    INTERVAL_NUM = 32
    LNG_START = -74.02
    LNG_STOP = -73.95
    LNG_INTERVAL = abs(LNG_STOP - LNG_START) / INTERVAL_NUM
    LAT_START = 40.67
    LAT_STOP = 40.77
    LAT_INTERVAL = abs(LAT_STOP - LAT_START) / INTERVAL_NUM
    for year in range(2015, 2016):
        for mon in range(1, 13):
            if mon < 10:
                date_str = str(year) + '0' + str(mon)
            else:
                date_str = str(year) + str(mon)
            file_str = taxi_path+'bike_%s' % date_str
            if os.path.exists(file_str):
                print('bike_%s' % date_str + ' Exist!!!')
            else:
                bike_stat(date_str)


if __name__ == '__main__':
    bike_count()
