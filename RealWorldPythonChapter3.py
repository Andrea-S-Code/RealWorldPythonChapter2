from collections import Counter
import re
import requests
import bs4
import nltk
from nltk.corpus import stopwords


def main():
    url = "http://www.analytictech.com/mb021/mlk.htm"  # grabbing the speech from the websote
    responce = requests.get(
        url, timeout=10
    )  # scrape the website, with wait, of the url speech
    responce.raise_for_status()  # check to make sure it scrapped correctly
    responce_txt = bs4.BeautifulSoup(
        responce.text, "html.parser"
    )  # save the text and parse the html from it
    p_elems = [
        element.text for element in responce_txt.find_all("p")
    ]  # loop and save the paragraph elements in p_elems
    speech = " ".join(p_elems)  # join the elements in a string

    speech = speech.replace(")mowing", "knowing")  # fix a typo
    speech = re.sub(
        r"\s+", " ", speech
    )  # sub theextra spaces for just one space with regex
    speech_alpha = re.compile(
        "^a-zA-Z"
    )  # recompile to make sure that the speech contains only alphabet letters
    speech = speech_alpha.sub(" ", speech)  # replce non letters with a space
    speech_final = re.sub(
        r"\s+", " ", speech
    )  # once again, replace multi spaces with just one space

    while True:  # loop for asking user for numbers
        user_num_words = input(
            "Enter max number of words per sentence: "
        )  # ask and save user inpur for max numbers of words per sentence
        user_num_sent_summ = input(
            "enter number of sentences for summary: "
        )  # ask and save user input for number of sentace summary
        if (
            user_num_words.isdigit() and user_num_sent_summ.isdigit()
        ):  # make sure that the the user input is a number
            break
        else:
            print("Enter numbers please")  # print is the input is anything but a number

    speech_no_stop = remove_stop_words(
        speech_final
    )  # remove stop words that dont add context to the speech
    word_freq = get_word_freq(
        speech_no_stop
    )  # get the freq dist of a speech without stop words
    sent_scores = score_sents(
        speech, word_freq, user_num_words
    )  # score sentences on relevence
    counter = Counter(sent_scores)  # keep track of the sentace scores

    summary = counter.most_common(
        int(user_num_words)
    )  # create a summary with the most common words limited by the user specified number of words0

    # print the summary
    print("SUMMARY: \n")
    for i in summary:
        print(i[0])


def remove_stop_words(speech_final):
    stop_words = set(stopwords.words("english"))  # create a set of english stop words
    no_stop_final_speech = ""  # create a string for the soon-to-be refined speech
    for word in nltk.word_tokenize(speech_final):  # loop though tokenized speech
        if (
            word.lower() not in stop_words
        ):  # if the lowercase word is not in the set of stopped words
            no_stop_final_speech += word + " "  # add it to the new string
    return no_stop_final_speech  # retun the new speech with no stop words


def get_word_freq(no_stop_final_speech):
    word_freq = nltk.FreqDist(
        nltk.word_tokenize(no_stop_final_speech.lower())
    )  # create the frew dist of the tokenized speech that is lowercased
    return word_freq


def score_sents(OG_speech, word_freq, user_num_words):
    sent_scores = dict()  # create a new dict for the sentace scores
    OG_speech_token = nltk.sent_tokenize(
        OG_speech
    )  # take the orignal speech and tokeniz the sentences of it
    for token in OG_speech_token:  # loop through each token
        sent_scores[token] = 0  # set the key value to 0
        words = nltk.word_tokenize(
            token.lower()
        )  # save the token sentences and tokenize the word in a lower case format
        word_count = len(words)  # count the number of words per sentence
        if word_count <= int(
            user_num_words
        ):  # if there is less or equal words in the sentence
            for word in words:  # loop through each word
                if word in word_freq.keys():  # if the word is in the freq dist
                    sent_scores[token] += word_freq[word]  # add it to the key value
            sent_scores[token] = (
                sent_scores[token] / word_count
            )  # divide the key divided by the word count
    return sent_scores  # return the sentence scores


if __name__ == "__main__":  # run it!!!
    main()
