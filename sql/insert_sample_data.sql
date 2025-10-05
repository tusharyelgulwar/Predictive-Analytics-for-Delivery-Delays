-- Insert Sample Data for Delivery Analytics

USE delivery_analytics;
GO

-- Insert Carriers
INSERT INTO carriers (carrier_name, reliability_score, avg_delivery_time_hours) VALUES
('UPS', 0.92, 36),
('FedEx', 0.89, 32),
('DHL', 0.87, 48),
('USPS', 0.85, 72),
('Amazon', 0.94, 24);

-- Insert Package Types
INSERT INTO package_types (package_type, handling_complexity, avg_weight_lbs, requires_special_handling) VALUES
('standard', 1.0, 5.0, 0),
('express', 1.2, 3.5, 0),
('overnight', 1.5, 2.8, 0),
('fragile', 2.0, 8.5, 1),
('hazardous', 2.5, 12.0, 1),
('oversized', 1.8, 25.0, 1);

-- Insert Weather Conditions
INSERT INTO weather_conditions (condition_name, delay_factor, severity_score) VALUES
('clear', 1.0, 1),
('cloudy', 1.05, 2),
('rain', 1.2, 3),
('heavy_rain', 1.5, 4),
('snow', 1.8, 4),
('storm', 2.0, 5),
('fog', 1.3, 3);

-- Insert Regions
INSERT INTO regions (region_name, region_code, avg_distance_miles, population_density) VALUES
('Northeast', 'NE', 150.5, 320.8),
('Southeast', 'SE', 180.2, 145.3),
('Midwest', 'MW', 220.7, 89.2),
('Southwest', 'SW', 280.4, 67.8),
('West Coast', 'WC', 195.6, 210.4),
('Mountain', 'MT', 340.8, 45.6),
('Great Lakes', 'GL', 165.3, 156.7),
('Gulf Coast', 'GC', 200.1, 98.4);

-- Generate Sample Shipments (This will be replaced by Python script for larger dataset)
DECLARE @i INT = 1;
DECLARE @carrier_id INT;
DECLARE @package_type_id INT;
DECLARE @origin_region_id INT;
DECLARE @destination_region_id INT;
DECLARE @distance DECIMAL(8,2);
DECLARE @weight DECIMAL(8,2);
DECLARE @pickup_date DATETIME2;
DECLARE @scheduled_delivery_date DATETIME2;
DECLARE @weather_pickup VARCHAR(50);
DECLARE @weather_delivery VARCHAR(50);
DECLARE @is_delayed BIT;
DECLARE @delay_hours INT;
DECLARE @actual_delivery_date DATETIME2;

WHILE @i <= 1000
BEGIN
    -- Random selection of dimensions
    SET @carrier_id = (SELECT TOP 1 carrier_id FROM carriers ORDER BY NEWID());
    SET @package_type_id = (SELECT TOP 1 package_type_id FROM package_types ORDER BY NEWID());
    SET @origin_region_id = (SELECT TOP 1 region_id FROM regions ORDER BY NEWID());
    SET @destination_region_id = (SELECT TOP 1 region_id FROM regions WHERE region_id != @origin_region_id ORDER BY NEWID());
    
    -- Generate realistic values
    SET @distance = CAST(RAND() * 500 + 10 AS DECIMAL(8,2));
    SET @weight = CAST(RAND() * 50 + 0.5 AS DECIMAL(8,2));
    SET @pickup_date = DATEADD(day, -CAST(RAND() * 365 AS INT), GETDATE());
    SET @scheduled_delivery_date = DATEADD(hour, CAST(RAND() * 120 + 24 AS INT), @pickup_date);
    
    -- Weather conditions
    SET @weather_pickup = CASE 
        WHEN RAND() < 0.6 THEN 'clear'
        WHEN RAND() < 0.8 THEN 'cloudy'
        WHEN RAND() < 0.9 THEN 'rain'
        WHEN RAND() < 0.95 THEN 'snow'
        ELSE 'storm'
    END;
    
    SET @weather_delivery = CASE 
        WHEN RAND() < 0.6 THEN 'clear'
        WHEN RAND() < 0.8 THEN 'cloudy'
        WHEN RAND() < 0.9 THEN 'rain'
        WHEN RAND() < 0.95 THEN 'snow'
        ELSE 'storm'
    END;
    
    -- Calculate delay probability based on factors
    DECLARE @delay_probability DECIMAL(3,2) = 0.15; -- Base 15% delay rate
    
    -- Adjust based on distance
    IF @distance > 300 SET @delay_probability = @delay_probability + 0.1;
    IF @distance > 500 SET @delay_probability = @delay_probability + 0.1;
    
    -- Adjust based on weather
    IF @weather_pickup IN ('rain', 'snow', 'storm') SET @delay_probability = @delay_probability + 0.2;
    IF @weather_delivery IN ('rain', 'snow', 'storm') SET @delay_probability = @delay_probability + 0.15;
    
    -- Adjust based on package type
    IF @package_type_id IN (4, 5, 6) SET @delay_probability = @delay_probability + 0.1; -- fragile, hazardous, oversized
    
    -- Determine if delayed
    SET @is_delayed = CASE WHEN RAND() < @delay_probability THEN 1 ELSE 0 END;
    
    IF @is_delayed = 1
    BEGIN
        SET @delay_hours = CAST(RAND() * 48 + 2 AS INT);
        SET @actual_delivery_date = DATEADD(hour, @delay_hours, @scheduled_delivery_date);
    END
    ELSE
    BEGIN
        SET @delay_hours = 0;
        SET @actual_delivery_date = @scheduled_delivery_date;
    END;
    
    -- Insert shipment
    INSERT INTO shipments (
        tracking_number, carrier_id, package_type_id, origin_region_id, destination_region_id,
        distance_miles, package_weight_lbs, pickup_date, scheduled_delivery_date, actual_delivery_date,
        is_delayed, delay_hours, weather_condition_at_pickup, weather_condition_at_delivery,
        is_weekend_pickup, is_weekend_delivery, is_holiday_season
    ) VALUES (
        'TRK' + RIGHT('000000' + CAST(@i AS VARCHAR), 6),
        @carrier_id, @package_type_id, @origin_region_id, @destination_region_id,
        @distance, @weight, @pickup_date, @scheduled_delivery_date, @actual_delivery_date,
        @is_delayed, @delay_hours, @weather_pickup, @weather_delivery,
        CASE WHEN DATEPART(WEEKDAY, @pickup_date) IN (1, 7) THEN 1 ELSE 0 END,
        CASE WHEN DATEPART(WEEKDAY, @actual_delivery_date) IN (1, 7) THEN 1 ELSE 0 END,
        CASE WHEN MONTH(@pickup_date) IN (11, 12) THEN 1 ELSE 0 END
    );
    
    SET @i = @i + 1;
END;

PRINT 'Sample data inserted successfully!';


