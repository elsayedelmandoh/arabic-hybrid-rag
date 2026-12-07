import json, os, re, sys, time, urllib.parse, urllib.request
API="https://ar.wikipedia.org/w/api.php"
UA={"User-Agent":"arabic-hybrid-rag-eval/1.0 (offline study corpus; github.com/elsayedelmandoh)"}
TITLES=["المصنف بايز ساذج","تشات جي بي تي","محول (تعلم الآلة)","نموذج لغوي كبير",
 "شبكة عصبونية التفافية","ذاكرة بصرية قصيرة الأمد","نقل التعلم","ترجمة آلية",
 "تعرف المحارف البصري","تحليل المشاعر","تنقيب في النصوص","استخراج المعلومات (ذكاء اصطناعي)",
 "مدونة نصية","نموذج حقيبة الكلمات","خوارزميات وراثية","منطق ضبابي","نظام خبير",
 "بيانات ضخمة","حوسبة سحابية","علم البيانات","إنترنت الأشياء","واقع افتراضي",
 "مركبة ذاتية القيادة","حوسبة كمومية","أمن الحاسوب","جبر خطي","نظرية الاحتمال","إحصاء",
 "تعلم غير مراقب"]
def get(title):
    q=urllib.parse.urlencode({"action":"query","prop":"extracts","explaintext":1,"redirects":1,
                              "titles":title,"format":"json"})
    for a in range(2):
        try:
            with urllib.request.urlopen(urllib.request.Request(API+"?"+q,headers=UA),timeout=45) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            print("err",type(e).__name__,file=sys.stderr); time.sleep(8)
    return {}
def main(start=0, count=len(TITLES)):
    n=len([f for f in os.listdir("data/docs") if f.endswith(".txt") and not f.lower().startswith("readme")])
    for title in TITLES[start:start+count]:
        d=get(title)
        for p in d.get("query",{}).get("pages",{}).values():
            t=p.get("title"); text=re.sub(r"\n{3,}","\n\n",p.get("extract","") or "").strip()
            if not t or len(text)<2500: print("SKIP",title,len(text)); break
            n+=1
            name="%02d_%s.txt"%(n,re.sub(r"[^\w\u0600-\u06FF-]+","_",t)[:40])
            open("data/docs/"+name,"w",encoding="utf-8").write(text[:8000])
            print("OK",name,t,len(text[:8000]))
        time.sleep(4)
    print("COUNT",n)
if __name__=="__main__":
    # usage: python tools/fetch_corpus.py [start] [count]   (run from the repo root)
    main(int(sys.argv[1]) if len(sys.argv)>1 else 0, int(sys.argv[2]) if len(sys.argv)>2 else len(TITLES))
