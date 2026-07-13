from pyspark.sql import SparkSession

# Create Spark Session
spark = SparkSession.builder.appName("Iris Prediction").getOrCreate()

# Load Dataset
df = spark.read.csv("dataset/iris.csv", header=True, inferSchema=True)

# Display Dataset
print("Iris Dataset:")
df.show(10)

# Print Total Rows
print("Total Rows:", df.count())

# Print Column Names
print("Columns:", df.columns)

spark.stop()