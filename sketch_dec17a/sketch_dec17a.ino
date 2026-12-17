#include <OneWire.h>
#include <DallasTemperature.h>

#define ONE_WIRE_BUS 2          // DS18B20 data wire on digital pin 2
#define SOIL_MOISTURE_PIN A0    // soil moisture AOUT on analog pin A0

OneWire oneWire(ONE_WIRE_BUS);
DallasTemperature sensors(&oneWire);

void setup() {
  Serial.begin(9600);           // must match the bridge (9600)
  sensors.begin();
}

void loop() {
  // Temperature (DS18B20)
  sensors.requestTemperatures();
  float tempC = sensors.getTempCByIndex(0);

  // Moisture: average 5 readings to reduce noise
  long total = 0;
  for (int i = 0; i < 5; i++) {
    total += analogRead(SOIL_MOISTURE_PIN);
    delay(10);
  }
  int rawMoisture = total / 5;

  // One line per reading, exactly in this format
  Serial.print("Temp: ");
  Serial.print(tempC, 2);
  Serial.print(" C  |  Moisture Raw (A0): ");
  Serial.println(rawMoisture);

  delay(1000);
}