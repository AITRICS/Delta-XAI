import pickle

# Load data
with open("maes_svrc_pos_train.pkl", "rb") as f:
    train_pos = pickle.load(f)
with open("maes_svrc_neg_train.pkl", "rb") as f:
    train_neg = pickle.load(f)
with open("maes_sah_pos_test.pkl", "rb") as f:
    test_pos = pickle.load(f)
with open("maes_sah_neg_test.pkl", "rb") as f:
    test_neg = pickle.load(f)

# Concatenate lists for each key
train = {
    key: train_pos[key] + train_neg[key] 
    for key in train_pos.keys()
}
test = {
    key: test_pos[key] + test_neg[key]
    for key in test_pos.keys()
}

# Save merged data
with open("maes_svrc_train.pkl", "wb") as f:
    pickle.dump(train, f)
with open("maes_sah_test.pkl", "wb") as f:
    pickle.dump(test, f)