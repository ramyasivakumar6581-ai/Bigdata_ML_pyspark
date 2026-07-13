from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# Create Spark Session
spark = SparkSession.builder.appName("IrisClassification").getOrCreate()

# Load Dataset
data = spark.read.csv("dataset/iris.csv", header=True, inferSchema=True)

# Convert Species to Numeric Labels
from pyspark.ml.feature import StringIndexer
indexer = StringIndexer(inputCol="Species", outputCol="label")
data = indexer.fit(data).transform(data)

# Combine Features
assembler = VectorAssembler(
    inputCols=["Sepal_Length","Sepal_Width","Petal_Length","Petal_Width"],
    outputCol="features"
)

data = assembler.transform(data)

# Split Dataset
train_data, test_data = data.randomSplit([0.8,0.2], seed=42)

# Train Model
dt = DecisionTreeClassifier(featuresCol="features", labelCol="label")
model = dt.fit(train_data)

# Prediction
predictions = model.transform(test_data)

# Accuracy
evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
)

accuracy = evaluator.evaluate(predictions)
print("Accuracy:", accuracy)

predictions.select(
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "species",
    "prediction"
).show(10)

model.write().overwrite().save("models/iris_model")

print("Model saved successfully!")

spark.stop()
