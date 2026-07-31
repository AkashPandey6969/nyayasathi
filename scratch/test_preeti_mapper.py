import re
import npttf2utf
import os
import sys

mapper = npttf2utf.FontMapper(os.path.join(npttf2utf.__path__[0], 'map.json'))
text = "दफा ३०७। बेइज्जती गरेमा हुने सजाय : (१) कसैले कसैको बेइज्जती गरे वा गराएमा निजलाई दुई वर्षसम्म कैद वा बीस हजार रुपैयाँसम्म जरिबाना वा दुवै सजाय हुनेछ। t/ ljB'tLo jf cGo cfd ;~rf/sf dfWodaf6 a]OHhtL u/] jf u/fPdf To:tf] ;hfodf yk Ps jif{;Dd s}b / bz xhf/ ?k}ofF;Dd hl/afgf x'g]5 . उपदफा (२) s;}n] s;}nfO{ a]OHhtL u/] jf u/fPsf] 7xl/Pdf a]OHhtL ul/Psf] JolQmnfO{ s;\"/sf] uDeL/tf, To:tf] JolQmsf] k|lti7fdf kg{ uPsf] c;/ tyf ljB'tLo jf cGo cfd;~rf/sf dfWodaf6 a]OHhtL u/]sf] ePdf To:tf] s'/f ;d]tnfO{ ljrf/ u/L s;\"/bf/af6 dgfl;a Ifltk\"lt{ / To:tf] JolQmnfO{ s;\"/bf/af6 d'2fdf nfu]sf] vr{ ;d]t e/fpg' kg]{5 ."

text = text.replace('(', '\uE001').replace(')', '\uE002')
tokens = re.split(r'(\s+)', text)
new_tokens = []
for t in tokens:
    if t.isspace() or not t:
        new_tokens.append(t)
        continue
    ascii_chars = len(re.findall(r'[a-zA-Z\[\]\{\}\\|\;\:\'\"\,\.\/\?\!\@\#\$\%\^\&\*\-\_\=\+0-9]', t))
    deva_chars = len(re.findall(r'[\u0900-\u097F]', t))
    if ascii_chars > deva_chars and ascii_chars > 0:
        if not re.search(r'\b(the|and|of|to|in|is|for|act|law|section)\b', t.lower()):
            try:
                t = mapper.map_to_unicode(t, 'Preeti')
            except:
                pass
    new_tokens.append(t)
res = ''.join(new_tokens).replace('\uE001', '(').replace('\uE002', ')')
sys.stdout.reconfigure(encoding='utf-8')
print(res)
