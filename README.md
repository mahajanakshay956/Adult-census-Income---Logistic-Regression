# Adult-census-Income---Logistic-Regression
This dataset contains demographic and employment-related information used to predict whether a person’s annual income exceeds $50K. It is based on the well-known Adult Census Income dataset. 

This project demonstrates a complete Machine Learning workflow using the Adult Census Income Dataset. The goal is to predict whether a person earns more than $50K annually using Logistic Regression, and later analyze dimensionality reduction using Principal Component Analysis (PCA).

 ## 📂 Dataset Overview

- <a href="https://github.com/mahajanakshay956/Adult-census-Income---Logistic-Regression/blob/main/Adult%20Census%20Income.csv">Download dataset Here</a>

The dataset includes demographic and employment attributes such as:

Age

Education & Education Level (numeric)

Workclass

Occupation

Marital Status

Capital Gain / Loss

Hours per Week

Country

Income (Target: <=50K or >50K)

This dataset is widely used for binary classification problems, especially to understand socio-economic patterns.

### Connecting to the Dataset

You can load the dataset into any ML environment such as Jupyter, VSCode, or Google Colab.

Minimal example:

from google.colab import drive

drive.mount('/content/drive')

### Importing Libraries 
import pandas as pd

import numpy as np

import matplotlib.pyplot as plt

import seaborn as sns

### Identifying Missing Values

The dataset contains "?" which acts as hidden missing values.
These must be replaced and counted.

Minimal example:

df.replace("?", None, inplace=True)
df.isnull().sum()

### Store file path and convert to dataframe
file_path = '/content/drive/MyDrive/Analysis with Python Dataset/Adult Census Income.csv'

df = pd.read_csv(file_path)

### Check shape of dataset
df.shape

### View summary of dataframe
df.info()

### Preview dataset
df.head()

### Replace the "?" with Nan
df[df == '?'] = np.nan                                  # All the values in the dataset with '?' will be replaced by Nan

### Identify the missing values
missing_values = df.isnull().sum()

print(missing_values)

### Impute missing values with mode
for col in ['workclass', 'occupation', 'native.country']:

    df[col].fillna(df[col].mode()[0], inplace=True)

### check for null values
df.isnull().sum()

## EDA process

### BarPlot
sns.barplot(x='income', y='age', data=df)

plt.show()

### Histogram of age
sns.histplot(x='age', hue='income', data=df,bins=20, kde=True)

plt.show()

### (KDE) Density Plots
df.plot(kind='density',subplots=True, layout=(3,2),sharex=False)

### Box and Whiskers Plot
df.plot(kind='box',subplots=True, layout=(3,2),sharex=False)

### Correlation
num = df.select_dtypes(include=[np.number]).drop(columns=['income_gt_50k'], errors='ignore')  

if not num.empty:

    corr = num.corr()
    
    plt.figure(figsize=(6,5))
    
    plt.matshow(corr, cmap='coolwarm') 
    
    plt.colorbar()
    
    plt.xticks(range(len(corr.columns)), list(corr.columns), rotation=90)  
    
    plt.yticks(range(len(corr.columns)), list(corr.columns))   
    
    plt.title('Correlation matrix (numeric features)')
    
    plt.show()
    
    print(corr)

## Setting feature vector and target variable
X = df.drop(['income'], axis=1)

y = df['income']

### Checking the separated data from target varaibale
X.head()

### Split data into separate training and test set
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.3, random_state = 0)

### Feature Engineering - Encode categorical variables
from sklearn import preprocessing

categorical = ['workclass', 'education', 'marital.status', 'occupation', 'relationship', 'race', 'sex', 'native.country'] 

for feature in categorical:

        le = preprocessing.LabelEncoder()
        
        X_train[feature] = le.fit_transform(X_train[feature])
        
        X_test[feature] = le.transform(X_test[feature])
        
### Feature Scaling
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = pd.DataFrame(scaler.fit_transform(X_train), columns = X.columns)

X_test = pd.DataFrame(scaler.transform(X_test), columns = X.columns)

X_train.head()

### Logistic Regression model with all features
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score

logreg = LogisticRegression()  

logreg.fit(X_train, y_train) 

y_pred = logreg.predict(X_test)

print('Logistic Regression accuracy score with all the features: {0:0.4f}'. format(accuracy_score(y_test, y_pred)))

---------------------------------------------------------------------------------------------------------------------
Logistic Regression accuracy score with all the features: 0.8218
---------------------------------------------------------------------------------------------------------------------


## Logistic Regression with PCA (Principal Component Analysis)

### (PCA) is a dimensionality reduction technique that can be used to reduce a larger set of feature variables into a smaller set that still contains most of the variance in the larger set.

### Import PCA
from sklearn.decomposition import PCA

pca = PCA()

X_train = pca.fit_transform(X_train) 

pca.explained_variance_ratio_       

### Logistic Regression with first 13 features
X = df.drop(['income','native.country'], axis=1)

y = df['income']                                        

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.3, random_state = 0)    # Split the dataset into training and testing sets

categorical = ['workclass', 'education', 'marital.status', 'occupation', 'relationship', 'race', 'sex']

for feature in categorical:

        le = preprocessing.LabelEncoder()
        
        X_train[feature] = le.fit_transform(X_train[feature])
        
        X_test[feature] = le.transform(X_test[feature])

X_train = pd.DataFrame(scaler.fit_transform(X_train), columns = X.columns)

X_test = pd.DataFrame(scaler.transform(X_test), columns = X.columns)

logreg = LogisticRegression()

logreg.fit(X_train, y_train)

y_pred = logreg.predict(X_test)

print('Logistic Regression accuracy score with the first 13 features: {0:0.4f}'. format(accuracy_score(y_test, y_pred)))

-----------------------------------------------------------------------------------------------------------------------
Logistic Regression accuracy score with the first 13 features: 0.8213
-----------------------------------------------------------------------------------------------------------------------


### Logistic Regression with first 12 features
X = df.drop(['income','native.country', 'hours.per.week'], axis=1)

y = df['income']                                                    

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.3, random_state = 0)  

categorical = ['workclass', 'education', 'marital.status', 'occupation', 'relationship', 'race', 'sex']

for feature in categorical:

        le = preprocessing.LabelEncoder()
        
        X_train[feature] = le.fit_transform(X_train[feature])
        
        X_test[feature] = le.transform(X_test[feature])

X_train = pd.DataFrame(scaler.fit_transform(X_train), columns = X.columns)

X_test = pd.DataFrame(scaler.transform(X_test), columns = X.columns)

logreg = LogisticRegression()

logreg.fit(X_train, y_train)

y_pred = logreg.predict(X_test)

print('Logistic Regression accuracy score with the first 12 features: {0:0.4f}'. format(accuracy_score(y_test, y_pred)))

------------------------------------------------------------------------------------------------------------------------
Logistic Regression accuracy score with the first 12 features: 0.8227
------------------------------------------------------------------------------------------------------------------------

### Logistic Regression with first 11 features
X = df.drop(['income','native.country', 'hours.per.week', 'capital.loss'], axis=1)

y = df['income']                                       

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.3, random_state = 0)      

categorical = ['workclass', 'education', 'marital.status', 'occupation', 'relationship', 'race', 'sex']

for feature in categorical:

        le = preprocessing.LabelEncoder()
        
        X_train[feature] = le.fit_transform(X_train[feature])
        
        X_test[feature] = le.transform(X_test[feature])

X_train = pd.DataFrame(scaler.fit_transform(X_train), columns = X.columns)

X_test = pd.DataFrame(scaler.transform(X_test), columns = X.columns)

logreg = LogisticRegression()

logreg.fit(X_train, y_train)

y_pred = logreg.predict(X_test)

print('Logistic Regression accuracy score with the first 11 features: {0:0.4f}'. format(accuracy_score(y_test, y_pred)))

-------------------------------------------------------------------------------------------------------------------------
Logistic Regression accuracy score with the first 11 features: 0.8186
-------------------------------------------------------------------------------------------------------------------------








