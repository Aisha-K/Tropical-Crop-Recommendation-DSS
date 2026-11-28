from ecocrop_rules import rank_crops

#flow

#user inputs 
TEST_INPUTS = {
    "mean_min_temp_c": 15.0,
    "mean_max_temp_c": 30.0,
    "annual_rainfall_mm": 800.0,
    "soil_ph": 6.5,
    "fertility": "medium",
    "salinity": "low",
}

#annual rainfall and temp can be predicted, or averages used
def get_weather_data(location):
    #TODO: Implement a function to fetch weather data for the given location. This function should return the mean minimum temperature, mean maximum temperature, and annual rainfall for the location.
    return None

#soil ph, fertility, and salinity should be given by farmer
def get_ranked_suitability(location, soil_ph, fertility, salinity):
    rank_results = rank_crops()


def predict_yield(crops, weather_data, geo_data):
    #TODO: Implement a function to predict crop yield based on the provided data.
    # uses the ensemble model
    return None


def get_prices(crop):
    return None

def combined_dss():
    #TODO: Implement a combined decision support system that 
    # integrates both the crop suitability ranking and the yield 
    # prediction model.

    ranked_crops = get_ranked_suitability(location, soil_ph, fertility, salinity)    


    return None


def main():
    #test
    pass