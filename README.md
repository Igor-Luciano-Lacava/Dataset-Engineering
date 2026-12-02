# Dataset-Engineering
This is a research project, where a synthetic dataset is treated with ML algorithms and this data is setup ready for a AI model consuming.

This project aims to take a synthetic dataset that simulates the measurement of industrial machine parameters, such as process temperature, air temperature, rotational speed (RPM), torque, and tool usage time, for each product manufactured. The dataset used was AI4I-PMDI, which simulates the capture of these metrics by different sensors. Each sensor captures a different combination of metrics, and the remaining ones are null whenever a specific sensor is used in the production process.

The pipelines were split following the medallion architecture. The bronze layer handled ingestion, standardization of column names, and casting of all data types to string. In the silver layer, I imputed the missing parameters in each row and calculated tool usage time deterministically. I also applied the correct data type to each column and added flags for traceability. The gold layer was used for data annotation and for consolidating a complete training dataset for ML.

The code was built in Databricks using declarative pipelines and can be found on the master branch.
