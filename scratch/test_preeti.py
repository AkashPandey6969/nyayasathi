from nepali_unicode_converter.convert import Converter

converter = Converter()
mixed_text = "दफा २८०. hfn;fhL lnvt ;2] ;/x Jojxf/df Nofpg gx'g]"

try:
    res1 = converter.preeti_to_unicode("hfn;fhL lnvt ;2] ;/x")
    print("Pure Preeti:", res1)
except Exception as e:
    print("Pure Preeti failed:", e)

try:
    res2 = converter.preeti_to_unicode(mixed_text)
    print("Mixed:", res2)
except Exception as e:
    print("Mixed failed:", e)
