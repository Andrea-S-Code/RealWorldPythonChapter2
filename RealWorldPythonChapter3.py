from collections import Counter
import re
import requests
import bs4
import nltk
from nltk.corpus import stopwords


def main():
    url = "http://www.analytictech.com/mb021/mlk.htm"
    responce = requests.get(url, timeout=10)
    responce.raise_for_status()
    responce_txt = bs4.BeautifulSoup(responce.text, "html.parser")
    p_elems = [element.text for element in responce_txt.find_all("p")]
    speech = " ".join(p_elems)

    speech = speech.replace(")mowing", "knowing")
    speech = re.sub(r"\s+", " ", speech)
    speech_alpha = re.compile("^a-zA-Z")
    speech = speech_alpha.sub(" ", speech)
    speech_final = re.sub(r"\s+", " ", speech)

    while True:
        user_num_words = input("Enter max number of words per sentence: ")
        user_num_sent_summ = input("enter number of sentences for summary: ")
        if user_num_words.isdigit() and user_num_sent_summ.isdigit():
            break
        else:
            print("Enter numbers please")

    speech_no_stop = remove_stop_words(speech_final)
    word_freq = get_word_freq(speech_no_stop)
    sent_scores = score_sents(speech, word_freq, user_num_words)
    counter = Counter(sent_scores)

    summary = counter.most_common(int(user_num_words))

    print("SUMMARY: \n")
    for i in summary:
        print(i[0])


def remove_stop_words(speech_final):
    stop_words = set(stopwords.words("english"))
    no_stop_final_speech = ""
    for word in nltk.word_tokenize(speech_final):
        if word.lower() not in stop_words:
            no_stop_final_speech += word + " "
    return no_stop_final_speech


def get_word_freq(no_stop_final_speech):
    word_freq = nltk.FreqDist(nltk.word_tokenize(no_stop_final_speech.lower()))
    return word_freq


def score_sents(OG_speech, word_freq, user_num_words):
    sent_scores = dict()
    OG_speech_token = nltk.sent_tokenize(OG_speech)
    for token in OG_speech_token:
        sent_scores[token] = 0
        words = nltk.word_tokenize(token.lower())
        word_count = len(words)
        if word_count <= int(user_num_words):
            for word in words:
                if word in word_freq.keys():
                    sent_scores[token] += word_freq[word]
            sent_scores[token] = sent_scores[token] / word_count
    return sent_scores


if __name__ == "__main__":
    main()
