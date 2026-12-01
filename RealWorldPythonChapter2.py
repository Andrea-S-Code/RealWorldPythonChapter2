import nltk  # import natrual language processing lib
from nltk.corpus import stopwords  # import stop words lib
import matplotlib.pyplot as plt  # import ploting stuff

LINES = ["-", ":", "--"]  # lines for later on


def main():
    strings_by_author = dict()  # make new dict for the author -> words
    strings_by_author["doyle"] = (
        text_to_string(  # text file to single string of hound by doyle
            "/home/randomgeekonline/Downloads/hound.txt"
        )
    )
    strings_by_author["wells"] = (
        text_to_string(  # text file to single string of war by wells
            "/home/randomgeekonline/Downloads/war.txt"
        )
    )
    strings_by_author["unknown"] = (
        text_to_string(  # text file to single string of author: unkown of lost
            "/home/randomgeekonline/Downloads/lost.txt"
        )
    )

    print(strings_by_author["doyle"][:300])  # print 300 words of the doyle test "hound"

    words_by_author = make_word_dict(
        strings_by_author
    )  # function to make a word dictionary (seperate strings)
    len_shortest_corpus = find_shortest_corpus(
        words_by_author
    )  # find the shortest corpus by the dictionary
    word_length_test(words_by_author, len_shortest_corpus)  # determine word length
    stopwords_test(
        words_by_author, len_shortest_corpus
    )  # detirmine number of stop words
    parts_of_speech_test(words_by_author, len_shortest_corpus)  # test parts of speech
    vocab_test(words_by_author)  # test vocab of authors
    jaccard_test(words_by_author, len_shortest_corpus)  # conduct the jaccard test


def text_to_string(filename):
    """Read text file & return a string"""
    with open(filename, encoding="utf-8", errors="ignore") as infile:  # open/close file
        return infile.read()  # read the file


def make_word_dict(strings_by_author):
    """return dict of tokenized words by corpus by author"""
    words_by_author = dict()  # make new dict for words by a specific author
    for author in strings_by_author:  # loop for each author
        tokens = nltk.word_tokenize(
            strings_by_author[author]
        )  # tokenize the words from strings of a specific author
        words_by_author[author] = [
            token.lower() for token in tokens if token.isalpha()
        ]  # make sure that the tokens are lowercase and in the alphabet
    return words_by_author  # send back the tokenized words by specific author


def find_shortest_corpus(words_by_author):
    """return length of shortest corpus"""
    word_count = []  # make a list to keep track of words
    for author in words_by_author:  # loop for each author
        word_count.append(
            len(words_by_author[author])
        )  # add the length of the words from a specific author
        print(
            "\nNumber of words for {} = {}\n".format(
                author, len(words_by_author[author])
            )
        )
    len_shortest_corpus = min(word_count)  # pick shortest corpus
    print("length shortest corpus = {}\n".format(len_shortest_corpus))
    return len_shortest_corpus


def word_length_test(words_by_author, len_shortest_corpus):
    """Plot word length freq. by author, truncted to shortest corpus length"""
    by_author_length_freq_dist = (
        dict()
    )  # make a new dict for the author length freq distribution
    plt.figure(1)
    plt.ion()
    for i, author in enumerate(words_by_author):
        word_length = [
            len(word) for word in words_by_author[author][:len_shortest_corpus]
        ]
        by_author_length_freq_dist[author] = nltk.FreqDist(word_length)
        by_author_length_freq_dist[author].plot(
            15, linestyle=LINES[i], label=author, title="Word Length"
        )
    plt.legend()
    # plt.show()


def stopwords_test(words_by_author, len_shortest_corpus):
    """Plot stopwords freq by author, truncated to shortest corpus length"""
    stopwords_by_author_freq_dist = dict()
    plt.figure(2)
    stop_words = set(stopwords.words("english"))
    print("Number of stopwords = {}\n".format(len(stop_words)))
    print("Stopwords = {}\n".format(len(stop_words)))

    for i, author in enumerate(words_by_author):
        stopwords_by_author = [
            word
            for word in words_by_author[author][:len_shortest_corpus]
            if word in stop_words
        ]
        stopwords_by_author_freq_dist[author] = nltk.FreqDist(stopwords_by_author)
        stopwords_by_author_freq_dist[author].plot(
            50, label=author, title="50 Most Common Stopwords"
        )
    plt.legend()
    # plt.show()


def parts_of_speech_test(words_by_author, len_shortest_corpus):
    """Plot author use of parts of speech such as nouns, verbs, adverbs, etc."""
    by_author_pos_freq_dist = dict()
    plt.figure(3)
    for i, author in enumerate(words_by_author):
        pos_by_author = [
            pos[1]
            for pos in nltk.pos_tag(words_by_author[author][:len_shortest_corpus])
        ]
        by_author_pos_freq_dist[author] = nltk.FreqDist(pos_by_author)
        by_author_pos_freq_dist[author].plot(
            35, label=author, linestyle=LINES[i], title="Part of speech"
        )
    plt.legend()
    # plt.show()


def vocab_test(words_by_author):
    """Compare author vocab using the chisquared stat test"""
    chisquared_by_author = dict()
    for author in words_by_author:
        if author != "unknown":
            combined_corpus = (words_by_author[author]) + (words_by_author["unknown"])
            author_porportion = (len(words_by_author[author])) / len(combined_corpus)
            combined_freq_dist = nltk.FreqDist(combined_corpus)
            most_common_words = list(combined_freq_dist.most_common(1000))
            chisquared = 0
            for word, combined_count in most_common_words:
                observed_count_author = words_by_author[author].count(word)
                expected_count_author = combined_count * author_porportion
                chisquared += (
                    observed_count_author - expected_count_author
                ) ** 2 / expected_count_author
                chisquared_by_author[author] = chisquared
            print("chisquared for {} = {:.1f}".format(author, chisquared))
    most_likely_author = min(chisquared_by_author, key=chisquared_by_author.get)
    print("Most likely author by vocab is {}\n".format(most_likely_author))


def jaccard_test(words_by_author, len_shortest_corpus):
    """calculate Jaccard similarity of each known corpus to unknown corpus"""
    jaccard_by_author = dict()
    unique_words_unknown = set(words_by_author["unknown"][:len_shortest_corpus])
    authors = (author for author in words_by_author if author != "unknown")
    for author in authors:
        unique_words_author = set(words_by_author[author][:len_shortest_corpus])
        shared_words = unique_words_author.intersection(unique_words_unknown)
        jaccard_sim = float(len(shared_words)) / (
            len(unique_words_author) + len(unique_words_unknown) - len(shared_words)
        )

        jaccard_by_author[author] = jaccard_sim
        print("Jaccard similarity for {} = {}".format(author, jaccard_sim))
    most_likely_author = max(jaccard_by_author, key=jaccard_by_author.get)
    print("Most likely author by similarity is {}".format(most_likely_author))


if __name__ == "__main__":
    main()
