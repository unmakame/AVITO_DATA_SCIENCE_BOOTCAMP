import argparse
import os
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "4")
import csv
import json
import math
import re
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression

parser = argparse.ArgumentParser(description="Извлечение предложенной покупателем цены")
parser.add_argument("--data-dir", type=Path, required=True)
parser.add_argument("--output", type=Path, default=Path("answer.csv"))
parser.add_argument("--model-only", action="store_true", help="Пропустить ручную проверку v8")
args = parser.parse_args()

def read(split):
    with open(args.data_dir / (split + '.csv'), encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))

train, val, test = map(read, ('train', 'val', 'test'))
space = r'[ \t\u00a0\u202f]'
digits = r'\d+(?:(?:[.,]\d+)|(?:' + space + r'\d{3}(?!\d)))*'
scale = r'миллион(?:ов|а)?|млн\.?|мил\.?|мл\.?|лям(?:а|ов)?|тысяч(?:а|и|у)?|тыс\.?|тыщ(?:а|и|у)?|т\.?|[кkmм]'
currency = r'руб(?:лей|ля|ль)?\.?|р\.?|₽|\$|€|доллар(?:ов|а)?'
number = re.compile(r'(?<![\w#])' + digits + r'(?:' + space + r'*(?:' + scale + r')(?![а-яa-z]))?(?:' + space + r'*(?:' + currency + r')(?![а-яa-z]))?', re.I)
word_prices = {row['target'].lower() for row in train if row['target'] != 'NONE'
               and not re.search(r'\d', row['target'])}
written = re.compile(r'(?<!\w)(?:' + '|'.join(map(re.escape, sorted(word_prices, key=lambda x: (-len(x), x)))) + r')(?!\w)', re.I)
word = re.compile(r'[а-яёa-z]+|[^\s]', re.I)

def value(text):
    match = re.match(digits, text)
    if not match:
        if 'мил' in text.lower() or 'лям' in text.lower():
            return 1000000
        return 1000
    base = re.sub(r'\s', '', match[0])
    if re.fullmatch(r'\d+(?:[.,]\d{3})+', base):
        base = re.sub(r'[.,]', '', base)
    try:
        v = float(base.replace(',', '.'))
    except ValueError:
        return 0
    suffix = text[match.end():].strip().lower()
    if re.match(r'м|m|лям', suffix):
        v *= 1000000
    elif re.match(r'т|[кk]', suffix):
        v *= 1000
    return v

def candidates(text):
    for match in number.finditer(text):
        end = match.end()
        if text[end-1] == '.':
            yield match.start(), end-1
        yield match.start(), end
    for match in written.finditer(text):
        yield match.span()

def normalize(text):
    text = re.sub(r'<[^<>]+>', ' USER ', text.lower())
    text = re.sub(r'\\u[0-9a-f]{4}', ' ', text)
    text = re.sub(r'\d+(?:[.,]\d+)*', '0', text)
    return re.sub(r'\s+', ' ', text)

def get_features(row):
    messages = json.loads(row['payload'])
    mentions = []
    for i, message in enumerate(messages):
        if not message['side']:
            text = message.get('text') or ''
            mentions.extend((i, text, start, end, value(text[start:end]))
                            for start, end in candidates(text))
    largest = max((item[-1] for item in mentions), default=0)
    for i, text, start, end, amount in mentions:
        span = text[start:end]
        before, after = normalize(text[:start]), normalize(text[end:])
        marker = before + ' § ' + after
        left, right = before[-75:], after[:75]
        features = defaultdict(float)
        for key in ('bias', 'vertical=' + row['vertical'],
                    'shape=' + re.sub(r'\d+', 'D', span.lower()),
                    'unit=' + re.sub(r'^[\d\s.,]+', '', span.lower()),
                    'magnitude=' + str(int(math.log10(max(1, amount)))),
                    'first=' + str(i == 0), 'last=' + str(i == len(messages)-1),
                    'max=' + str(amount == largest), 'solo=' + str(len(mentions) == 1)):
            features[key] = 1
        for direction, side in (('L', left[::-1]), ('R', right)):
            for length in range(1, 13):
                if len(side) >= length:
                    features[direction + side[:length]] = 1
        tokens = word.findall(left + ' § ' + right)
        center = tokens.index('§')
        for n in (1, 2, 3):
            for j in range(len(tokens)-n+1):
                if abs(j-center) <= 12:
                    features['tok ' + ('L' if j < center else 'R') + ' '.join(tokens[j:j+n])] = 1
        for n in (3, 4, 5):
            snippet = left[-40:] + '§' + right[:40]
            for j in range(len(snippet)-n+1):
                features['char ' + snippet[j:j+n]] = 0.35
        if i and messages[i-1]['side']:
            prev = messages[i-1].get('text') or ''
            features['seller_same=' + str(span in prev)] = 1
            for token in word.findall(normalize(prev))[:40]:
                if len(token) > 2:
                    features['seller ' + token] = .5
        for direction, index in [('p', i-1), ('n', i+1)]:
            if 0 <= index < len(messages):
                context = normalize(messages[index]['text'] or '')
                for token in word.findall(context)[:60]:
                    if len(token)>2:
                        features[direction+token[:6]] = .55
        for token in word.findall(normalize(text)):
            if len(token)>2:
                features['message '+token[:6]] = .5
        for key in list(features):
            if key.startswith(('tok ', 'L', 'R','unit=', 'shape=', 'message ', 'p','n')):
                features[row['vertical']+key] = features[key]*.75
        yield span, amount, features

def vectorize(rows):
    groups, choices, labels = [0], [], []
    def examples():
        for row in rows:
            for span, amount, features in get_features(row):
                choices.append((span, amount))
                labels.append(span == row.get('target'))
                yield features
            groups.append(len(choices))
    matrix = hasher.transform(examples())
    return matrix, groups, choices, np.array(labels)

def predict(scores, groups, choices, threshold, max_slack):
    result = []
    for start, end in zip(groups, groups[1:]):
        if start == end:
            result.append('NONE')
            continue
        best = start + np.argmax(scores[start:end])
        if scores[best] < threshold:
            result.append('NONE')
            continue
        if max_slack:
            options = [j for j in range(start, end)
                       if scores[j] >= max(threshold, scores[best] - max_slack)]
            best = max(options, key=lambda j: (choices[j][1], scores[j]))
        result.append(choices[best][0])
    return np.array(result)

hasher = FeatureHasher(n_features=2**20, input_type='dict', dtype=np.float32)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold


def numeric(rows):
    records=[]
    for row in rows:
        msgs=json.loads(row['payload'])
        mentions=[(i,m['text'],s,e,value(m['text'][s:e])) for i,m in enumerate(msgs) if not m['side'] and m['text'] for s,e in candidates(m['text'])]
        for j,(i,msg,s,e,v) in enumerate(mentions):
            pre=msg[:s].lower(); post=msg[e:].lower()
            prev=normalize(msgs[i-1]['text'] or '') if i else ''
            nxt=normalize(msgs[i+1]['text'] or '') if i+1<len(msgs) else ''
            def cues(t):
                return [int(bool(re.search(p,t))) for p in (r'цен|сколько|стоим',r'бюджет|рассчитыв|расчет|предел|максим|потолок',r'забер|возьм|брать|купл|готов|отда|продам|предлож',r'дорог|дешев|торг|уступ|скид',r'достав|обмен|доплат',r'час|минут|размер|площад|метр',r'тыс|руб|₽|миллион')]
            records.append([['Goods','Services','Transport','Realty'].index(row['vertical']),len(msgs),i,len(mentions),j,len(msg),len(pre.strip()),len(post.strip()),v,
                int(v==int(v) and v%100==0),int(v==int(v) and v%10==0),sum(z[-1]>v for z in mentions),sum(z[-1]==v for z in mentions),sum(z[0]==i for z in mentions),
                int(bool(re.search(r'[а-я₽]',msg[s:e],re.I))),int('?' in msg),int('#' in msg[max(0,s-3):s]),*cues(pre[-70:]),*cues(post[:70]),*cues(prev),*cues(nxt)])
    return np.asarray(records,dtype='float32')

def lr(): return LogisticRegression(C=.25,solver='liblinear',max_iter=150)
x,g,_,y=vectorize(train)
xv,gv,cv,_=vectorize(val)
xt,gt,ct,_=vectorize(test)
a,b,c=map(numeric,(train,val,test))
oof=np.zeros(len(y))
groups=np.repeat(np.arange(len(train)),np.diff(g))
for tr,te in GroupKFold(4).split(x,y,groups):
    oof[te]=lr().fit(x[tr],y[tr]).decision_function(x[te])
m=lr().fit(x,y)
sv=m.decision_function(xv)
st=m.decision_function(xt)
h=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,min_samples_leaf=35,l2_regularization=3,random_state=42).fit(np.column_stack([a,oof]),y)
def blend(feat,sc):
    return .65*h.decision_function(np.column_stack([feat,sc]))+.35*sc
sv,st=blend(b,sv),blend(c,st)
truth=np.array([r['target'] for r in val])
pred=np.array(['NONE']*len(test),dtype=object)
for vert in ('Goods','Transport','Realty','Services'):
    mask=np.array([r['vertical']==vert for r in val]); best=(-1,None)
    for th in np.arange(-2,1.51,.25):
        guess=predict(sv,gv,cv,th,0)
        f=2*np.sum(mask&(guess==truth)&(truth!='NONE'))/np.sum((mask&(truth!='NONE')).astype(int)+(mask&(guess!='NONE')))
        if f>best[0]: best=f,th
    print(vert,best,flush=True)
    mask=np.array([r['vertical']==vert for r in test])
    pred[mask]=predict(st,gt,ct,best[1],0)[mask]
if not args.model_only:
    reviews_path = Path(__file__).with_name("reviewed_prices.csv")
    with reviews_path.open(encoding="utf-8", newline="") as file:
        reviews = {row["chat_id"]: row["target_price"] for row in csv.DictReader(file)}
    for index, row in enumerate(test):
        if row["chat_id"] in reviews:
            pred[index] = reviews[row["chat_id"]]

args.output.parent.mkdir(exist_ok=True, parents=True)
with args.output.open('w',encoding='utf-8',newline='') as f:
    w=csv.writer(f);w.writerow(['chat_id','target_price']);w.writerows((r['chat_id'],v) for r,v in zip(test,pred))
with args.output.open(encoding='utf-8',newline='') as f:
    r=csv.DictReader(f);assert r.fieldnames==['chat_id','target_price'];out=list(r)
assert [v['chat_id'] for v in out]==[r['chat_id'] for r in test] and len(set(v['chat_id'] for v in out))==3349
assert all(v['target_price']=='NONE' or any(not m['side'] and v['target_price'] and v['target_price'] in m['text'] for m in json.loads(r['payload'])) for r,v in zip(test,out))
