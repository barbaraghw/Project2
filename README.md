# Face Emotion Classifier Project

This is a project done using [Python](https://www.python.org/) that will categorize images of facial expressions into the following categories:

- Anger
- Disgust
- Fear
- Happiness
- Neutral
- Sadness
- Surprise

This project uses the [FER-2013](https://www.kaggle.com/datasets/msambare/fer2013) Dataset to train the CNN model into categorizing these types of expressions.

## How to train the model

You can now run the "train_model.py" file to create the model:

```
python train_model.py
```

## How to use the model

This repo includes a simple TKinter client that will ask you to either upload images or use the device's camera to get a facial expression, it will then use the generated model ("expression_classifier_mobilenet.h5") to try and categorize these faces as best as it can. For your convience, an already generated model is included in the repository, that way you don't need to run the "train_model.py" script.

Below are some of the graphs of the results from the training model:

![accuracy](graphs/accuracy.png)
![loss](graphs/loss.png)
![matrix](graphs/matrix.png)

To run this program, use this command:

```
streamlit run app.py
```