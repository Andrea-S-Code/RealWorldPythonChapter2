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
    plt.figure(1)  # figure 1 plot
    plt.ion()  # create figure
    for i, author in enumerate(
        words_by_author
    ):  # takes collection and returns an object
        word_length = [
            len(word)
            for word in words_by_author[author][
                :len_shortest_corpus
            ]  # for every word in within the range of the shortest corpus
        ]
        by_author_length_freq_dist[author] = nltk.FreqDist(
            word_length
        )  # Freq distribute mechanism
        by_author_length_freq_dist[author].plot(
            15, linestyle=LINES[i], label=author, title="Word Length"
        )  # plot that
    plt.legend()
    # plt.show()


def stopwords_test(words_by_author, len_shortest_corpus):
    """Plot stopwords freq by author, truncated to shortest corpus length"""
    stopwords_by_author_freq_dist = dict()  # make dict
    plt.figure(2)
    stop_words = set(
        stopwords.words("english")
    )  # make a lsit of all english stop words
    print("Number of stopwords = {}\n".format(len(stop_words)))
    print("Stopwords = {}\n".format(len(stop_words)))

    for i, author in enumerate(
        words_by_author
    ):  # grab all words by a specific author and retun as object
        stopwords_by_author = [
            word
            for word in words_by_author[author][:len_shortest_corpus]
            if word in stop_words
        ]  # for each word int the words_by_author list truncated into the range of the shortest list if teh word appears
        stopwords_by_author_freq_dist[author] = nltk.FreqDist(
            stopwords_by_author
        )  # make a freq dist
        stopwords_by_author_freq_dist[author].plot(
            50,
            label=author,
            title="50 Most Common Stopwords",  # plot settings
        )
    plt.legend()
    # plt.show()


def parts_of_speech_test(words_by_author, len_shortest_corpus):
    """Plot author use of parts of speech such as nouns, verbs, adverbs, etc."""
    by_author_pos_freq_dist = dict()  # make dict
    plt.figure(3)
    for i, author in enumerate(
        words_by_author
    ):  # make words by author an object to loop thro
        pos_by_author = [
            pos[1]
            for pos in nltk.pos_tag(words_by_author[author][:len_shortest_corpus])
        ]  # make a tag for all words by author is the range of the shortest corpus
        by_author_pos_freq_dist[author] = nltk.FreqDist(
            pos_by_author
        )  # make the tagged freq dist
        by_author_pos_freq_dist[author].plot(
            35,
            label=author,
            linestyle=LINES[i],
            title="Part of speech",  # plot it
        )
    plt.legend()
    # plt.show()


def vocab_test(words_by_author):
    """Compare author vocab using the chisquared stat test"""
    chisquared_by_author = dict()  # make dict
    for author in words_by_author:  # for each author
        if author != "unknown":  # as long as the author is not unknown
            combined_corpus = (
                (words_by_author[author]) + (words_by_author["unknown"])
            )  # combine words by specified author with the unkown one
            author_porportion = (len(words_by_author[author])) / len(
                combined_corpus
            )  # divide trhe length of words from author by the combined corpus
            combined_freq_dist = nltk.FreqDist(
                combined_corpus
            )  # creating the combined corpus freq dist
            most_common_words = list(
                combined_freq_dist.most_common(1000)
            )  # make a list of the 1000 most comon words
            chisquared = 0  # initlaize chisquared
            for (
                word,
                combined_count,
            ) in (
                most_common_words
            ):  # iterate words and combined count in most common words
                observed_count_author = words_by_author[author].count(
                    word
                )  # count number of each word author writes in the list
                expected_count_author = (
                    combined_count * author_porportion
                )  # times combined count anf author porportion to get  expected count
                chisquared += (
                    observed_count_author
                    - expected_count_author  # calculate the chisquared equation
                ) ** 2 / expected_count_author
                chisquared_by_author[author] = (
                    chisquared  # calculate the chisquare for eac author
                )
            print("chisquared for {} = {:.1f}".format(author, chisquared))
    most_likely_author = min(
        chisquared_by_author, key=chisquared_by_author.get
    )  # choose the min chisquare value
    print("Most likely author by vocab is {}\n".format(most_likely_author))


def jaccard_test(words_by_author, len_shortest_corpus):
    """calculate Jaccard similarity of each known corpus to unknown corpus"""
    jaccard_by_author = dict()  # make a new dict
    unique_words_unknown = set(
        words_by_author["unknown"][:len_shortest_corpus]
    )  # set the words from the unknown author to the same length as the shortest corpus length
    authors = (
        author for author in words_by_author if author != "unknown"
    )  # for each author in words_by_author as long as it is not the unknown author
    for author in authors:
        unique_words_author = set(
            words_by_author[author][:len_shortest_corpus]
        )  # set the length of the authors words to the length of the shortest corpus
        shared_words = unique_words_author.intersection(
            unique_words_unknown
        )  # save the intersection of the author's words and the unknown auhtors words
        jaccard_sim = float(len(shared_words)) / (
            len(unique_words_author)
            + len(unique_words_unknown)
            - len(shared_words)  # calculate the jaccard
        )

        jaccard_by_author[author] = (
            jaccard_sim  # save the result of the jaccard to the specific auhtor
        )
        print("Jaccard similarity for {} = {}".format(author, jaccard_sim))
    most_likely_author = max(
        jaccard_by_author, key=jaccard_by_author.get
    )  # pick the max value of the authors
    print("Most likely author by similarity is {}".format(most_likely_author))


if __name__ == "__main__":
    main()  # run the program!!
