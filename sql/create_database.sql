-- Create Database for Delivery Analytics
CREATE DATABASE delivery_analytics;
GO

USE delivery_analytics;
GO

-- Create Carriers Table
CREATE TABLE carriers (
    carrier_id INT IDENTITY(1,1) PRIMARY KEY,
    carrier_name VARCHAR(50) NOT NULL,
    reliability_score DECIMAL(3,2) DEFAULT 0.85,
    avg_delivery_time_hours INT DEFAULT 48,
    created_at DATETIME2 DEFAULT GETDATE()
);

-- Create Package Types Table
CREATE TABLE package_types (
    package_type_id INT IDENTITY(1,1) PRIMARY KEY,
    package_type VARCHAR(50) NOT NULL,
    handling_complexity DECIMAL(3,2) DEFAULT 1.0,
    avg_weight_lbs DECIMAL(8,2) DEFAULT 5.0,
    requires_special_handling BIT DEFAULT 0
);

-- Create Weather Conditions Table
CREATE TABLE weather_conditions (
    weather_id INT IDENTITY(1,1) PRIMARY KEY,
    condition_name VARCHAR(50) NOT NULL,
    delay_factor DECIMAL(3,2) DEFAULT 1.0,
    severity_score INT DEFAULT 1
);

-- Create Regions Table
CREATE TABLE regions (
    region_id INT IDENTITY(1,1) PRIMARY KEY,
    region_name VARCHAR(100) NOT NULL,
    region_code VARCHAR(10) NOT NULL,
    avg_distance_miles DECIMAL(8,2),
    population_density DECIMAL(8,2)
);

-- Create Shipments Table (Main Fact Table)
CREATE TABLE shipments (
    shipment_id INT IDENTITY(1,1) PRIMARY KEY,
    tracking_number VARCHAR(50) UNIQUE NOT NULL,
    carrier_id INT NOT NULL,
    package_type_id INT NOT NULL,
    origin_region_id INT NOT NULL,
    destination_region_id INT NOT NULL,
    distance_miles DECIMAL(8,2) NOT NULL,
    package_weight_lbs DECIMAL(8,2) NOT NULL,
    declared_value DECIMAL(10,2),
    pickup_date DATETIME2 NOT NULL,
    scheduled_delivery_date DATETIME2 NOT NULL,
    actual_delivery_date DATETIME2,
    is_delayed BIT,
    delay_hours INT,
    weather_condition_at_pickup VARCHAR(50),
    weather_condition_at_delivery VARCHAR(50),
    is_weekend_pickup BIT,
    is_weekend_delivery BIT,
    is_holiday_season BIT,
    created_at DATETIME2 DEFAULT GETDATE(),
    
    FOREIGN KEY (carrier_id) REFERENCES carriers(carrier_id),
    FOREIGN KEY (package_type_id) REFERENCES package_types(package_type_id),
    FOREIGN KEY (origin_region_id) REFERENCES regions(region_id),
    FOREIGN KEY (destination_region_id) REFERENCES regions(region_id)
);

-- Create Indexes for Performance
CREATE INDEX IX_shipments_carrier ON shipments(carrier_id);
CREATE INDEX IX_shipments_package_type ON shipments(package_type_id);
CREATE INDEX IX_shipments_pickup_date ON shipments(pickup_date);
CREATE INDEX IX_shipments_is_delayed ON shipments(is_delayed);
CREATE INDEX IX_shipments_distance ON shipments(distance_miles);


