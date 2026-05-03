class CustomerChurn:

    def main(self):
        from pathlib import Path
        import pandas as pd

        base_dir = Path(r'C:\user\learn\customer_churn')
        df_path = base_dir/'customer_churn.csv'

        try:
            customer_churn_df = pd.read_csv(df_path)
        except FileNotFoundError:
            return 'File not found.'
        
        X_train, X_test, y_train, y_test = self.preprocessing(customer_churn_df)
        pred = self.prediction(X_train, X_test, y_train, y_test)

        return print(f'ROC-AUC metric: {pred:.3f}')

    def preprocessing(self, customer_churn_df):
        from sklearn.pipeline import Pipeline
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import StandardScaler, OneHotEncoder
        from sklearn.impute import SimpleImputer
        from sklearn.model_selection import train_test_split
        import pandas as pd
        
        customer_churn_df['Churn'] = customer_churn_df['Churn'].map({'Yes':1, 'No':0})
        y = customer_churn_df['Churn']
        X = customer_churn_df.drop(['Churn', 'customerID'], axis=1)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=50, stratify=y)

        binary_features = ['SeniorCitizen']
        numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
        category_features = ['MultipleLines', 'InternetService' , 'OnlineSecurity' , 'OnlineBackup' , 
                             'DeviceProtection', 'TechSupport' , 'StreamingTV' , 'StreamingMovies', 
                             'Contract', 'PaymentMethod', 'gender', 'Partner', 'Dependents', 
                             'PhoneService', 'PaperlessBilling']
        
        for col in numeric_features:
            X_train[col] = pd.to_numeric(X_train[col], errors='coerce')
            X_test[col] = pd.to_numeric(X_test[col], errors='coerce')


        binary_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value=0))
        ])

        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])

        category_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('ohe', OneHotEncoder(handle_unknown='ignore'))
        ])

        create_preprocessor = ColumnTransformer(
            transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', category_transformer, category_features),
            ('bin', binary_transformer, binary_features)
        ])

        X_train = create_preprocessor.fit_transform(X_train)
        X_test = create_preprocessor.transform(X_test)

        return X_train, X_test, y_train, y_test
    
    def prediction(self, X_train, X_test, y_train, y_test):
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score

        model = LogisticRegression(random_state=50)
        model.fit(X_train, y_train)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        roc_auc = roc_auc_score(y_test, y_pred_proba)

        return roc_auc


model = CustomerChurn()
model.main()