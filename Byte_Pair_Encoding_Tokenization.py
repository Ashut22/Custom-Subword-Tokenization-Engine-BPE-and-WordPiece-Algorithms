import argparse
from collections import defaultdict, Counter
import re
import heapq
import time

def load_training_data(train_path):
    with open(train_path, "r", encoding="utf-8") as f:
        return f.read()

def train_bpe_tokenizer(text, vocab_size):
    if not text:
        return [], []
    print("counting word freq..")
    text= re.findall(r'\S+|\s+', text)
    word_counts = Counter(text)


    print("set the  vocab..")
    vocab = defaultdict(int)
    for word, cnt in word_counts.items():
        token = ' '.join(str(b) for b in word.encode('utf-8'))
        vocab[token] += cnt


    base_vocab = set()
    for tok_word in vocab:
        base_vocab.update(tok_word.split())
    
    merges = []
    print("comput initial pairs")
    pair_counts = defaultdict(int)
    for tok_word, count in vocab.items():
        tokens = tok_word.split()
        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i+1])
            pair_counts[pair] += count
    
    print("building min priority queue")
    pq = []
    for pair,count in pair_counts.items():
        a,b = pair
        pq.append((-count,(int(a),int(b))))
    heapq.heapify(pq)
    num_merges = vocab_size - len(base_vocab)


    print(f"starting {num_merges} merges")
    for _ in range(num_merges):
        if not pq:
            break
        while pq:
            neg_count, best_pair = heapq.heappop(pq)
            a,b = best_pair
            best_pair = (str(a),str(b))
            current_count = pair_counts[best_pair]
            if current_count == -neg_count and current_count > 0:
                break
        else:
            break  
            
        merges.append(best_pair)
        a, b = best_pair
        new_token = a + b
        pattern = re.compile(r'(?<!\S)' + re.escape(f"{a} {b}") + r'(?!\S)')

        aff_word = set()
        for tok in vocab:
            if f"{a} {b}" in tok:
                aff_word.add(tok)

        for tok_word in aff_word:
            count = vocab[tok_word]
            old_tok = tok_word.split()
            for j in range(len(old_tok) - 1):
                old_pair = (old_tok[j], old_tok[j+1])
                pair_counts[old_pair] -= count
                heapq.heappush(pq, (-pair_counts[old_pair], (int(old_tok[j]),int(old_tok[j+1]))))
            new_word = pattern.sub(new_token, tok_word)
            vocab[new_word] += count
            del vocab[tok_word]
            new_tok = new_word.split()
            for j in range(len(new_tok) - 1):
                new_pair = (new_tok[j], new_tok[j+1])
                pair_counts[new_pair] += count
                heapq.heappush(pq, (-pair_counts[new_pair], (int(new_tok[j]),int(new_tok[j+1]))))
        
        pair_counts[best_pair] = 0
    final_vocab = ["<pad>", "<unk>", "<s>", "</s>"]
    for token in base_vocab:
        final_vocab.append(token)
    
    
    for a, b in merges:
        pair = a+b
        if pair not in final_vocab:
            final_vocab.append(pair)
    return final_vocab, merges

def save_vocab(vocab, rollno, vocab_size):
    """Save vocabulary file in required format."""
    fname = f"{rollno}_assignment2_bpe_vocab_{vocab_size}.txt"
    with open(fname, "w", encoding="utf-8") as f:
        for token in vocab:
            lis = []
            if token in {"<pad>", "<unk>", "<s>", "</s>"}:
                f.write(token + "\n")
            else:
                i = 0
                while i < len(token):
                    flag = False
                    for j in range(min(3, len(token) - i), 0, -1):
                        byte_str = token[i:i+j]
                        if byte_str.isdigit() and 0 <= int(byte_str) <= 255:
                            lis.append(int(byte_str))
                            i += j
                            flag = True
                            break
                    if not flag:
                        i += 1

                if lis:
                    try:
                        word = bytes(lis).decode("utf-8")
                    except UnicodeDecodeError:
                        word = token
                    f.write(word + "\n")
                else:
                    f.write("\n")
    print(f"vocabulary saved {fname}")

def tokenize(text, tokenizer,vocab):
    """Tokenize input text using trained BPE model."""
    if not text:
        return []
    merge_pat = []
    for a, b in tokenizer:
        bigram = f"{a} {b}"
        rep = a + b
        pattern = re.compile(r'(?<!\S)' + re.escape(bigram) + r'(?!\S)')
        merge_pat.append((pattern, rep))
    
    tokens = []
    words = re.findall(r'\S+|\s+', text)
    for i, word in enumerate(words):
        if re.fullmatch(r'\s+', word):
            tokens.append(word)
            continue
        tokenized = ' '.join(str(b) for b in word.encode('utf-8'))
        for pattern, rep in merge_pat:
            tokenized = pattern.sub(rep, tokenized)
        
        for tok in tokenized.split():
            if tok in vocab:
                tokens.append(tok)
            else:
                tokens.append("-1111")  # nothing match with vocab so added a invalid unicode
        if i < len(words) - 1:
            tokens.append("<space>")
    return tokens

def detokenize(tokens):
    """Detokenize tokens back to original text with proper spacing."""
    ans = []
    byte_list = []
    for token in tokens:
        if re.fullmatch(r'\s+', token):
            ans.append(token)
            continue
        if token == "<space>":
            if byte_list:
                try:
                    word = bytes([int(b) for b in byte_list]).decode('utf-8')
                    ans.append(word)
                except UnicodeDecodeError:
                    ans.append("".join(str(b) for b in byte_list))
                byte_list = []
        elif token in {"<pad>", "<unk>", "<s>", "</s>"}:
            continue
        elif token =="-1111":
            ans.append("?")
        else:
            i = 0
            while i < len(token):
                flag = False
                for j in range(min(3, len(token) - i), 0, -1):
                    byte_str = token[i:i+j]
                    if byte_str.isdigit() and 0 <= int(byte_str) <= 255:
                        byte_list.append(int(byte_str))
                        i += j
                        flag = True
                        break
                if not flag:
                    i += 1

    if byte_list:
        try:
            word = bytes([int(b) for b in byte_list]).decode('utf-8')
            ans.append(word)
        except UnicodeDecodeError:
            ans.append("".join(str(b) for b in byte_list))
    return "".join(ans)

def save_tokens(tokens, rollno):
    fname = f"{rollno}_assignment2_bpe_tokens.txt"
    with open(fname, "w", encoding="utf-8") as f:
        for token in tokens:
            lis = []
            if token in {"<pad>", "<unk>", "<s>", "</s>"}:
                f.write(token + "\n")
            else:
                i = 0
                while i < len(token):
                    flag = False
                    for j in range(min(3, len(token) - i), 0, -1):
                        byte_str = token[i:i+j]
                        if byte_str.isdigit() and 0 <= int(byte_str) <= 255:
                            lis.append(int(byte_str))
                            i += j
                            flag = True
                            break
                    if not flag:
                        i += 1

                if lis:
                    try:
                        word = bytes(lis).decode("utf-8")
                    except UnicodeDecodeError:
                        word = token
                    f.write(word + "\n")
                else:
                    f.write("\n")
    print(f"Tokens saved as {fname}")
def save_detokenized(text, rollno):
    fname = f"{rollno}_assignment2_bpe_detokenized.txt"
    with open(fname, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Detokenized text saved as {fname}")
if __name__ == "__main__":
    start = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=str, required=True)
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--vocab_size", type=int, required=True)
    args = parser.parse_args()
    rollno = "220242"
    print("loading train data...")
    train_text = load_training_data(args.train)
    print("train bpe...")
    vocab, tokenizer = train_bpe_tokenizer(train_text, args.vocab_size)
    save_vocab(vocab, rollno, args.vocab_size)

    print("saving token input text...")
    with open(args.input, "r", encoding="utf-8") as f:
        sample_text = f.read()
    tokens = tokenize(sample_text, tokenizer,vocab)
    save_tokens(tokens, rollno)

    print("detok process...")
    detok_text = detokenize(tokens)
    save_detokenized(detok_text, rollno)
    print("done!")
    print(f"total time taken by code is {time.time() - start:0.2f}")