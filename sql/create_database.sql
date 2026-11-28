/*
    Customer Churn Analytics: database and table setup for SQL Server.
    Run once in SSMS (or sqlcmd) before running the ETL pipeline:

        sqlcmd -S localhost -E -i sql/create_database.sql

    Safe to re-run: existing objects are left untouched.
*/

IF DB_ID(N'CustomerChurnDB') IS NULL
    CREATE DATABASE CustomerChurnDB;
GO

USE CustomerChurnDB;
GO

IF OBJECT_ID(N'dbo.TelcoChurn', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.TelcoChurn
    (
        customerID       NVARCHAR(20)   NOT NULL PRIMARY KEY,
        gender           NVARCHAR(10)   NOT NULL,
        SeniorCitizen    BIT            NOT NULL,
        Partner          NVARCHAR(3)    NOT NULL,
        Dependents       NVARCHAR(3)    NOT NULL,
        tenure           INT            NOT NULL CHECK (tenure >= 0),
        PhoneService     NVARCHAR(3)    NOT NULL,
        MultipleLines    NVARCHAR(25)   NOT NULL,
        InternetService  NVARCHAR(20)   NOT NULL,
        OnlineSecurity   NVARCHAR(25)   NOT NULL,
        OnlineBackup     NVARCHAR(25)   NOT NULL,
        DeviceProtection NVARCHAR(25)   NOT NULL,
        TechSupport      NVARCHAR(25)   NOT NULL,
        StreamingTV      NVARCHAR(25)   NOT NULL,
        StreamingMovies  NVARCHAR(25)   NOT NULL,
        Contract         NVARCHAR(30)   NOT NULL,
        PaperlessBilling NVARCHAR(3)    NOT NULL,
        PaymentMethod    NVARCHAR(50)   NOT NULL,
        MonthlyCharges   DECIMAL(10, 2) NOT NULL CHECK (MonthlyCharges >= 0),
        TotalCharges     DECIMAL(10, 2) NOT NULL CHECK (TotalCharges >= 0),
        Churn            NVARCHAR(3)    NOT NULL CHECK (Churn IN ('No', 'Yes'))
    );
END;
GO
