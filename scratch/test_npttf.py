import os
import npttf2utf
from npttf2utf import FontMapper

map_json = os.path.join(npttf2utf.__path__[0], 'map.json')
mapper = FontMapper(map_json)

text = "दफा २८०. hfn;fhL lnvt ;2] ;/x Jojxf/df Nofpg gx'g] M -!_ s;}n] hfn;fhL lnvt xf] eGg] yfxf kfO{ jf yfxf kfpg' kg]{ dgfl;a sf/0f eO{ To:tf] lnvt ;2] ;/x Jojxf/df Nofpg x'Fb}g ."

try:
    res = mapper.map_to_unicode(text, 'Preeti')
    print("Converted:")
    print(res)
except Exception as e:
    print("Failed:", repr(e))
