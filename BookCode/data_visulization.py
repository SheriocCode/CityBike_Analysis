import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random

df=pd.read_csv('./Dataset/NYC_Citybike/2015/201501-citibike-tripdata.csv',sep=',')
print(df.head())

df_columns= [
    'starttime', 'stoptime',
    'start station longitude','start station latitude',
    'end station longitude', 'end station latitude'
]
#开始时间 结束时间 
#开始点经度 维度
#结束点经度 维度
new_col_name = [
    'pick_up_time', 'drop_off_time',
    'pick_up_lon', 'pick_up_lat',
    'drop_off_lon', 'drop_off_lat'
]

df = df.loc[:,df_columns]
df.columns = new_col_name
print(df.head())

plt.hist(df['pick_up_lat'],bins=list(np.arange(40.67,40.78,0.002)))
plt.title('Latitude Hist Map')
plt.plot()
plt.show()

plt.hist(df['pick_up_lon'],bins=list(np.arange(-74.02,-73.95,0.002)))
plt.title('Pick Up Longitude Hist Map')
plt.plot()
plt.show()

df_main = df
sample_index = random.sample(list(range(len(df_main))),int(len(df_main)/30))
df_sample = df.iloc[sample_index,:]
plt.figure(figsize=(10,10)) #画图的大小
plt.scatter(df_sample['pick_up_lon'], df_sample['pick_up_lat'],alpha=0.3,s=0.2)
plt.plot()
plt.show()
