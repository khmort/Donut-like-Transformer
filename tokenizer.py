import re
import string


class DocxTokenizer:

    def __init__(self):

        self.word_to_idx = {}
        self.idx_to_word = {}
        self.size = 0
        self.regex = f'(<\?)|(<\/)|<|(\?>)|(\/>)|>|\d|((\w+[:/.-]*)*\w+)|[\s{string.punctuation}]'
        self.ignore_words = ['\n', '']

        self.add_word('<unk>')
        self.add_word('<sos>')
        self.add_word('<eos>')

    def add_word(self, word: str):
        if not word in self.word_to_idx.keys():
            self.word_to_idx[word] = self.size
            self.idx_to_word[self.size] = word
            self.size += 1
    
    def get_index(self, word: str):
        if word in self.word_to_idx.keys():
            return self.word_to_idx[word]
        else:
            return 0
    
    def get_word(self, idx):
        if idx in self.idx_to_word:
            return self.idx_to_word[idx]
        else:
            return "<unk>"

    def make_dictionary(self, xml):
        for char in xml:
            if not char in self.ignore_words:
                self.add_word(char)
    
    def detokenize(self, tokens):
        xml = ""
        for token in tokens:
            xml = xml + self.get_word(token)
        return xml
    
    def size(self):
        return len(self.word_to_idx)
    
    def get_words(self):
        return self.word_to_idx.keys()

    def tokenize(self, text):
        tokens = []
        for char in text:
            if not char in self.ignore_words:
                tokens.append(self.get_index(char))
        return [self.get_index("<sos>")] + tokens + [self.get_index("<eos>")]