import argparse
from collections import defaultdict
import re
import heapq
import math
import time

def load_training_data(train_path):
    with open(train_path, "r", encoding="utf-8") as f:
        return f.read()
def fxn1(word):
    if re.fullmatch(r'\s+', word):
        return [word]
    lis = []
    for i in range(len(word)):
        if i == 0:
            lis.append(word[i])
        else:
            lis.append("##" + word[i])
    return lis


def cal_like(f_new, f1, f2, tot):
    if f_new > 0 and f1 > 0 and f2 > 0 and tot > 0:
        return (f_new - f1 - f2) * math.log(f_new / tot)
    return 1e-9

def merge_rule(a, b):
    if a.startswith("##"):
        a = a[2:]
    if b.startswith("##"):
        b = b[2:]
    return "##" + a + b

def train_wordpiece_tokenizer(text, vocab_size):
    if not text:
        return [], []
    words = re.findall(r'\S+|\s+', text)
    word_freq = defaultdict(int)
    for token in words:
        word_freq[token] += 1

    vocab = set()
    word_to_sub = {}
    for word in word_freq:
        pieces = fxn1(word)
        word_to_sub[word] = pieces
        for s in pieces:
            vocab.add(s)


    total = 0
    char_freq = defaultdict(int)
    pairs_count = defaultdict(int)
    pairs_token = defaultdict(set)


    for word, subs in word_to_sub.items():
        freq = word_freq[word]
        for ch in subs:
            char_freq[ch] += freq
            total += freq
        for i in range(len(subs) - 1):
            pair = (subs[i], subs[i+1])
            pairs_count[pair] += freq
            pairs_token[pair].add(word)


    pq = []
    for pair, cnt in pairs_count.items():
        a, b = pair
        score = cal_like(cnt, char_freq[a], char_freq[b], total)
        heapq.heappush(pq, (-score, pair, cnt))
    
    num_merge = vocab_size - len(vocab)
    merges = {}
    
    for _ in range(num_merge):
        if not pq:
            break
        while pq:
            neg_score, pair, freq = heapq.heappop(pq)
            if pairs_count[pair] == freq and freq > 0:
                break
        else:
            break
        a, b = pair
        merged_token = merge_rule(a, b)
        merges[pair] = merged_token
        aff_word = set(pairs_token.get(pair, []))
        if not aff_word:
            continue

        for word in aff_word:
            old_subs = word_to_sub[word]
            freq = word_freq[word]
            new_subs = []
            i = 0
            while i < len(old_subs):
                if i < len(old_subs) - 1 and old_subs[i] == a and old_subs[i+1] == b:
                    new_subs.append(merged_token)
                    i += 2
                else:
                    new_subs.append(old_subs[i])
                    i += 1
           
            for ch in old_subs:
                char_freq[ch] -= freq
            
            for ch in new_subs:
                char_freq[ch] += freq
            
            for i in range(len(old_subs) - 1):
                op = (old_subs[i], old_subs[i+1])
                pairs_count[op] -= freq
            
            for i in range(len(new_subs) - 1):
                np = (new_subs[i], new_subs[i+1])
                pairs_count[np] += freq
                pairs_token[np].add(word)
            
            word_to_sub[word] = new_subs
        total = sum(char_freq.values())
        for pair, cnt in pairs_count.items():
            if cnt > 0:
                a, b = pair
                score = cal_like(cnt, char_freq[a], char_freq[b], total)
                heapq.heappush(pq, (-score, pair, cnt))
    
    final_vocab = ["<pad>", "<unk>", "<s>", "</s>"] + list(vocab)
    for val in merges.values():
        final_vocab.append(val)
    return final_vocab, merges

def save_vocab(vocab, rollno, vocab_size):
    fname = f"{rollno}_assignment2_wp_vocab_{vocab_size}.txt"
    with open(fname, "w", encoding="utf-8") as f:
        for token in vocab:
            f.write(token + "\n")
def tokenize(text, vocab):
    swoh = set()  # it stores token which start without "##"
    swh = set()   # it stores token

    for t in vocab:
        if not t.startswith("##"):
            swoh.add(t)
        else:
            swh.add(t[2:])
    max_len = max(len(t.replace("##", "")) for t in vocab)
    tokens = []
    words = re.findall(r'\S+|\s+', text) 
    for w in words:
        if re.fullmatch(r'\s+', w):
            tokens.append(w)
            continue
        i = 0
        l = len(w)
        while i < l:
            is_start = (i == 0)
            matched = False
            upper = min(max_len, l - i)

            for k in range(upper, 0, -1):
                sub = w[i:i+k]
                if is_start:
                    if sub in swoh:
                        tokens.append(sub)
                        i += k
                        matched = True
                        break
                else:
                    if sub in swh:
                        tokens.append("##" + sub)
                        i += k
                        matched = True
                        break
            if not matched:
                ch = w[i]
                if is_start:
                    tokens.append(ch if ch in swoh else "<unk>")
                else:
                    tokens.append("##" + ch if ch in swh else "<unk>")
                i += 1
    return tokens

def detokenize(tokens):
    detok = []
    for tok in tokens:
        if re.fullmatch(r'\s+', tok):
            detok.append(tok)
            continue
        if tok == "<unk>":
            detok.append("?")
            continue
        if tok.startswith("##"):
            detok.append(tok[2:])
        else:
            detok.append(tok)
    return ''.join(detok)

def save_tokens(tokens, rollno):
    fname = f"{rollno}_assignment2_wp_tokens.txt"
    with open(fname, "w", encoding="utf-8") as f:
        for tok in tokens:
            f.write(tok + "\n")


def save_detokenized(text, rollno):
    fname = f"{rollno}_assignment2_wp_detokenized.txt"
    with open(fname, "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    start = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=str, required=True)
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--vocab_size", type=int, required=True)
    args = parser.parse_args()
    rollno = "220242"
    train_text = load_training_data(args.train)
    vocab, tokenizer = train_wordpiece_tokenizer(train_text, args.vocab_size)
    save_vocab(vocab, rollno, args.vocab_size)
    
    with open(args.input, "r", encoding="utf-8") as f:
        sample_text = f.read()

    tokens = tokenize(sample_text,vocab)
    save_tokens(tokens, rollno)
    
    detok_text = detokenize(tokens)
    save_detokenized(detok_text, rollno)
    print(f"total time taken is {time.time() - start:0.2f}")






