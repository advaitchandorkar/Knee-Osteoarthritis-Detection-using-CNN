# # Import necessary libraries
# from pyspark.sql import SparkSession
# import pyspark.sql.functions as F
# import matplotlib.pyplot as plt

# # Initialize Spark session
# spark = SparkSession.builder \
#     .appName("Exploratory Data Analysis") \
#     .getOrCreate()

# # Load dataset (example: CSV)
# df = spark.read.csv("C:\\Users\\ASUS\\Downloads\\income.csv", header=True, inferSchema=True)

# # Display basic information about the dataset
# print("Schema:")
# df.printSchema()

# # Display summary statistics
# print("Summary Statistics:")
# df.describe().show()

# # Check for missing values
# print("Missing Values:")
# df.select([F.count(F.when(F.isnan(c) | F.col(c).isNull(), c)).alias(c) for c in df.columns]).show()

# # Data Visualization
# # Example: Histogram of a numerical feature
# feature_to_plot = 'age'
# df.select(feature_to_plot).rdd.flatMap(lambda x: x).histogram(10)
# plt.xlabel(feature_to_plot)
# plt.ylabel("Frequency")
# plt.title("Histogram of " + feature_to_plot)
# plt.show()

# # Feature Analysis
# # Example: Mean, median, and standard deviation of a numerical feature
# feature = 'age'
# print("Mean of", feature + ":", df.select(F.mean(feature)).collect()[0][0])
# print("Median of", feature + ":", df.approxQuantile(feature, [0.5], 0.01)[0])
# print("Standard Deviation of", feature + ":", df.select(F.stddev(feature)).collect()[0][0])

# # Correlation Analysis
# # Example: Pearson correlation between two numerical features
# feature1 = 'age'
# feature2 = 'income'
# print("Correlation between", feature1, "and", feature2 + ":", df.stat.corr(feature1, feature2))

# # Stop Spark session
# spark.stop()
import socket

def server_program():
    host = socket.gethostname()
    port = 2122
    server_socket = socket.socket()
    server_socket.bind((host, port))
    server_socket.listen(2)
    conn, address = server_socket.accept()
    print("Connection from: " + str(address))
    
    while True:
        data = conn.recv(1024).decode()
        if not data:
            break
        print("from connected user: " + str(data))
        data = input(' -> ')
        conn.send(data.encode())
    conn.close()

if __name__ == '__main__':
    server_program()
