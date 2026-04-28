import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Callable
from math import log, pi, e

class GaussianDistribution:
    def __init__(self, mean: float, std_dev: float):
        self.__mean = mean
        self.__std_dev = std_dev

    def likelihood(self, measurement: float) -> float:
        return 1 / (self.__std_dev * (2 * pi)**(1/2)) * e**(-1/2 * ((measurement - self.__mean) / self.__std_dev)**2)

class GaussianNaiveBayes:
    def __init__(self, train_data: pd.DataFrame, label_column: str):
        self.__labels = pd.unique(train_data[label_column])

        by_label = { label: train_data.loc[train_data[label_column] == label] for label in self.__labels }

        means = { label: by_label[label].mean(axis=0, numeric_only=True) for label in self.__labels }
        std_devs = { label: by_label[label].std(axis=0, numeric_only=True) for label in self.__labels }
        counts = { label: len(by_label[label]) for label in self.__labels }

        self.__distributions = {
            label: pd.Series({
                column: GaussianDistribution(means[label][column], std_devs[label][column])
                    for column in means[label].keys()
            }) for label in self.__labels
        }
        self.__priors = { label: counts[label] / len(train_data) for label in self.__labels }

    def classify(self, item: pd.Series):
        scores = { label: log(self.__priors[label]) for label in self.__labels }

        for label in self.__labels:
            for column in self.__distributions[label].keys():
                scores[label] += log(self.__distributions[label][column].likelihood(item[column]))

        return max(self.__labels, key=lambda label: scores[label])


def main():
    data = pd.read_csv("iris.csv")

    print(data.head())

    train_data, test_data = train_test_split(data)

    naive_bayes = GaussianNaiveBayes(train_data, "variety")

    varieties = pd.unique(test_data["variety"])

    hits = { variety: 0 for variety in varieties }
    misses = { variety: 0 for variety in varieties }

    for test_example in test_data.iloc:
        predicted = naive_bayes.classify(test_example)

        if predicted == test_example["variety"]:
            hits[test_example["variety"]] += 1
        else:
            misses[test_example["variety"]] += 1

    for variety in varieties:
        count = hits[variety] + misses[variety]
        accuracy = hits[variety] / count

        print(f"{variety} accuracy: {"%.2f" % accuracy}")

if __name__ == "__main__":
    main()
