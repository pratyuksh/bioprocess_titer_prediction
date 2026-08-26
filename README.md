# Bioprocess Titer Prediction: Supervised Learning

## Tooling

- uv for dependency management and virtual envs
- jupyter notebooks for data exploration and hypothesis testing
- ruff for linting and formatting
- Antigravity IDE with Gemini 3.6 Flash (medium / high) models


## Dependencies

- pytest for testing
- pydantic for data modeling
- matplotlib and seaborn for data visualization
- pandas for data manipulation
- scikit-learn for Machine Learning
- numpy for numerical operations
- fastapi for building the application
- uvicorn for running the application


## Part-1

### Data Understanding & Validation

- Time in days is always an integer. Thus, feed_start/end, ph_shift, temperature_shift, exp_duration are all integers as well. (Assumption: based on available training and test data)

- The length of an input time-series profile/observation should be equal to the number of time steps in the experiment plus 1.

- The temperature profile values should be temperature_start for time steps 0 to temperature_shift-1 and temperature_end for time steps temperature_shift to num_time_steps_in_days.

- The ph profile should be ph_start for time steps 0 to ph_shift-1 and ph_end for time steps ph_shift to num_time_steps_in_days.

- The feed_glc profile should be feed_glc_start for time steps 0 to feed_glc_shift-1 and feed_glc_end for time steps feed_glc_shift to num_time_steps_in_days.

- The feed_gln profile should be feed_gln_start for time steps 0 to feed_gln_shift-1 and feed_gln_end for time steps feed_gln_shift to num_time_steps_in_days.

- The initial values of amm, lac and lysed should be 0.1, 0.1 and 0 respectively.

- Temperature is in degrees Celsius.

- Currently, following is not validated:
    - pH value should be in the range 0 to 14.
    - Values of different input feed profiles should always be positive.
    - Values of different input observations should always be positive.
    - Temperature values should have an operating range?
    - In general, supplying operational ranges for all input parameters would make the data more robust.


Brief domain terminology gathered from [Glucose, Lactate and Nutrient Monitoring in Bioreactors Using Cell Culture Analyzers](https://www.bostonind.com/blog/monitoring-glucose-lactate-and-nutrients-in-bioreactors-using-cell-culture-analyzers) and internet:

- VCD: Viable Cell Density
- Glc: Glucose
- Gln: Glutamine
- Lac: Lactate
- Lysed: Lysed Cells / Lysis
- DO: Dissolved Oxygen
- Amm: Ammonium (Ammonia?)
- IVCD: Integral Viable Cell Density


### Data Exploration

See Jupyter notebook [data_exploration.ipynb](./notebooks/data_exploration.ipynb) for visualizations.

Some observations after exploring the training data:

- Duration of experiments is variable
    - ranges from 7 to 14 days --> Only a small number of time-steps in a time-series

- Data from 100 experiments available in the training set --> Limited data to train models

- Lysed and Ammonium are generally increasing

- Final iteration increases approximately linearly with experiment duration

- Final titeration is low when Glucose and Glutamine are high at the end of the experiment, and the general trend is linearly decreasing with increase in Glucose and Glutamine at harvest

- Final titeration is strongly correlated with IVCD, Max-VCD, Lysed @ Harvest and total feed of Glucose and Glutamine

- Input profiles and observations show strong correlation to each other


### Predictive Model Development

Based on Data Exploration and domain knowledge:

- As we have limited amount of data to train a model, there is high risk of overfitting if we use complex models such as Deep Learning based approaches. Thus, these or more complex approaches can be ruled out.

- As the time-series data (input profiles and observations) have only a small number of time steps, complex time-series models can be ruled out. Extracting simple features (min, max, total, etc.) from the time-series data and using them as features for a regression model seems more promising.

- We also need to keep in mind that the input data / features are correlated and that models that we select should be able to handle this well.

Development approach:

- Develop the following two models and compare them:
    1. Random Forest Regressor (Decision-tree based ensemble model, Non-linear)
    2. Ridge Regression (Linear Model with L2 Regularization)

- Compare the models using the following metrics:
    1. RMSE (Root Mean Squared Error)
    2. MAPE (Mean Absolute Percentage Error)
    3. R2 Score

- Use 5-fold cross-validation to evaluate the models and compare their performance.

- Select the model that performs best based on cross-validation performance.

See Jupyter notebook [model_development.ipynb](./notebooks/model_development.ipynb) for detailed model development and results.

Sources referenced:

- [Ridge vs Lasso Regression](https://www.geeksforgeeks.org/machine-learning/ridge-regression-vs-lasso-regression/)
- [Regression Metrics](https://www.geeksforgeeks.org/machine-learning/regression-metrics/)


### Model Selection and Final Training Pipeline

Based on the cross-validation results:

- Both Random Forest and Ridge Regressors perform far better than the simple baseline (mean) model.

- Ridge Regression has 18.3% MAPE and 0.776 R2-Score as compared to Random Forest Regressor's 20.3% MAPE and 0.686 R2-Score.

- Namely, Ridge has a 2% lower MAPE and higher R2-Score (i.e. it explains the variation in target variable better) than Random Forest.

Therefore, we choose Ridge Regression as our model of choice.

An additional benefit of using Ridge Regression is that since it is a linear model, the results are more interpretable. For instance, the model coefficients can be used to determine the contribution of each feature to the target variable, which may be useful/desirable by domain experts to optimize the process/experiment.

- We retrain the Ridge Regressor model for the whole training dataset and save the trained model.

- For clarity, this final training pipeline has been implemented in a separate notebook. See Jupyter notebook [model_training_pipeline.ipynb](./notebooks/model_training_pipeline.ipynb).

- Hyperparameter tuning was excluded from the scope of this exercise.


## Part-2

We build a FastAPI application that serves the trained [ridge_model_v1.0](./bin/ridge_model_v1.0.joblib) and exposes API endpoints as per the OpenAPI specification [inference_server_spec.yml](./openapi/inference_server_spec.yml).

The following steps are involved in building the FastAPI application:

1. Implement core inferencing logic:
   - Load the trained ML model, extract features from the input data as per model's feature requirements and return the prediction.
   - The implementation uses the existing data models for experiment inputs and outputs (from Part-1) and formalizes the logic from the Jupyter Notebook [model_training_pipeline.ipynb](./notebooks/model_training_pipeline.ipynb).
   - A Feature Extractor class is created that encapsulates the logic for feature extraction from the experiment inputs and exposes an interface for the ML models to use.
   - Automated tests are implemented for verifying the logic.

2. Create a new notebook [model_testing_pipeline.ipynb](./notebooks/model_testing_pipeline.ipynb) to evaluate the trained ML model on the test dataset. This notebook uses the inferencing logic implemented in the previous step.

3. Define a response schema in [inference_server_spec.yml](./openapi/inference_server_spec.yml) based on the outputs from the inferencing logic.

4. Create the FastAPI application with health check and predict endpoints as per the OpenAPI specification. The following steps are involved:
   - Data models are defined for predict request and response.
   - API request and response data models are mapped to the internal data models.
   - Health check endpoint is implemented.
   - Predict endpoint is implemented.
   - After initial manual testing, both endpoints were changed to asynchronous versions to support concurrent requests.
   - Automated integration tests are implemented for verifying the endpoints. For more details, see [Testing Architecture & Request Flow](#testing-architecture--request-flow).

5. Containerize the application with Docker:
   - A [Dockerfile](./docker/Dockerfile) is provided for packaging and serving the inference service in a Docker container.
   - `.dockerignore` excludes unnecessary local virtual environments, git data, and test caches from the build context.
   - Makefile targets (`docker-build` and `docker-run`) are included for easily building and running the container.


#### Manual Testing
After starting the server, go to docs at http://127.0.0.1:8000/docs. Here both the endpoints are available for testing, along with their documentation.

To test the predict endpoint, use the following example payload provided in [inference_server_spec.yml](./openapi/inference_server_spec.yml):

```json
{
  "timestamps": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
  "values": {
    "Z:FeedStart": [3.0],
    "Z:FeedEnd": [11.0],
    "Z:FeedRateGlc": [5.473684211],
    "Z:FeedRateGln": [6.263157895],
    "Z:phStart": [7.473684211],
    "Z:phEnd": [6.289473684],
    "Z:phShift": [13.0],
    "Z:tempStart": [36.26315789],
    "Z:tempEnd": [36.94736842],
    "Z:tempShift": [10.0],
    "Z:Stir": [194.7368421],
    "Z:DO": [76.05263158],
    "Z:ExpDuration": [14.0],
    "W:temp":
        [36.26315789, 36.26315789, 36.26315789, 36.26315789, 36.26315789,
         36.26315789, 36.26315789, 36.26315789, 36.26315789, 36.26315789,
         36.94736842, 36.94736842, 36.94736842, 36.94736842, 36.94736842],
    "W:pH":
        [7.473684211, 7.473684211, 7.473684211, 7.473684211, 7.473684211,
         7.473684211, 7.473684211, 7.473684211, 7.473684211, 7.473684211,
         7.473684211, 7.473684211, 7.473684211, 6.289473684, 6.289473684],
    "W:FeedGlc":
        [0.0, 0.0, 0.0, 5.473684211, 5.473684211,
         5.473684211, 5.473684211, 5.473684211, 5.473684211, 5.473684211,
         5.473684211, 0.0, 0.0, 0.0, 0.0],
    "W:FeedGln":
        [0.0, 0.0, 0.0, 6.263157895, 6.263157895,
         6.263157895, 6.263157895, 6.263157895, 6.263157895, 6.263157895,
         6.263157895, 0.0, 0.0, 0.0, 0.0],
    "X:VCD":
        [0.546521426, 1.52642442, 3.391525358, 5.450851815, 8.953292054,
         14.74039878, 19.66960395, 24.44569962, 26.98111557, 30.0734767,
         32.33476876, 34.61011132, 31.90627332, 29.50388441, 27.40298708],
    "X:Glc":
        [5.641989707, 5.918900191, 5.00440685, 2.87308255, 7.456571107,
         9.775066216, 12.17472247, 13.79244482, 15.06410531, 15.88424305,
         16.27836663, 16.7229174, 15.34448231, 12.69876831, 9.40848693],
    "X:Gln":
        [5.546565122, 4.594278416, 2.211346621, 0.0, 1.631148031,
         1.298586315, 0.0, 0.058292344, 0.166227846, 0.076252156,
         0.143125358, 0.142154302, 0.112451038, 0.024132758, 0.0],
    "X:Amm":
        [0.1, 0.16448739, 0.647280934, 0.521200891, 1.064386001,
         1.75232556, 2.143031564, 2.463444582, 2.771904012, 3.140880107,
         3.417891378, 3.633148322, 3.784863139, 3.722902708, 3.574253366],
    "X:Lac":
        [0.1, 0.454304279, 1.557714864, 2.766574382, 4.357631881,
         5.941497192, 6.971811041, 5.488813225, 4.924379073, 5.377594972,
         5.63580681, 4.754815534, 4.255638274, 3.600089071, 3.580613423],
    "X:Lysed":
        [0.0, 0.0, 0.0, 0.0, 0.0,
         0.008259313, 0.003444543, 0.016012977, 0.020569587, 0.035088543,
         0.056937534, 0.104036649, 0.174492602, 0.247210871, 0.393759333]
  }
}
```

### Testing Architecture & Request Flow

The API test suite uses an in-memory ASGI (Asynchronous Server Gateway Interface) client (`httpx.AsyncClient` with `ASGITransport`) to execute integration tests against the FastAPI application without opening external TCP network sockets.

#### Lifespan & Model Loading
In `tests/api/conftest.py`, `app.router.lifespan_context(app)` executes the app lifespan context manager, loading the pre-trained `TiterPredictor` model into memory once for the test session and cleaning it up after tests finish.

#### Request Flow

```
┌─────────────────────────┐
│     Pytest Function     │
└────────────┬────────────┘
             │  await client.post("/predict", json=...)
             ▼
┌─────────────────────────┐
│   httpx.AsyncClient     │  Builds ASGI Scope (path="/predict", method="POST", headers, body)
└────────────┬────────────┘
             │  Direct in-memory Python call (No TCP/Network socket)
             ▼
┌─────────────────────────┐
│      ASGITransport      │  Calls `await app(scope, receive, send)`
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  FastAPI / Starlette    │  1. Parses JSON & runs Pydantic validation (PredictRequest)
│       App Engine        │  2. Calls `predict(request)` route handler
└────────────┬────────────┘  3. `asyncio.to_thread` runs ML inference in background thread
             │  4. Maps output to `PredictResponse`
             ▼
┌─────────────────────────┐
│     httpx.Response      │  Returns `Response(status_code=200, json=...)` to test
└─────────────────────────┘
```

Sources referenced:

- [Microservices in Python using FastAPI](https://www.geeksforgeeks.org/python/microservice-in-python-using-fastapi/)
- [FastAPI and Uvicorn](https://www.geeksforgeeks.org/python/fastapi-uvicorn/)
- [FastAPI Lifespan Events](https://fastapi.tiangolo.com/advanced/events/#lifespan)
- [FastAPI Async Guide](https://fastapi.tiangolo.com/async/)
- [FastAPI Error Handling](https://fastapi.tiangolo.com/tutorial/handling-errors/)
