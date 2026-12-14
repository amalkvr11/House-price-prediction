def add_features(X):
    X = X.copy()
    X["rooms_per_household"] = X.total_rooms / X.households
    X["bedrooms_per_room"] = X.total_bedrooms / X.total_rooms
    X["people_per_household"] = X.population / X.households
    return X
