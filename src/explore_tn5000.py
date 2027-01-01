# explore_tn5000 v1
import os, collections, xml.etree.ElementTree as ET
root="data/tn5000/TN5000_forReview"
print("explore_tn5000 v1")
for name in ["train.txt","val.txt","test.txt","trainval.txt"]:
    p=os.path.join(root,"ImageSets","Main",name)
    if os.path.exists(p):
        lines=[l.strip() for l in open(p) if l.strip()]
        print(name, len(lines), lines[:3])
labels=collections.Counter(); bad=0
for f in sorted(os.listdir(os.path.join(root,"Annotations"))):
    try:
        r=ET.parse(os.path.join(root,"Annotations",f)).getroot()
        names=[o.findtext("name") for o in r.findall("object")]
        labels[tuple(names)]+=1
    except Exception as e:
        bad+=1
print("label combos:",labels.most_common(10),"bad xml:",bad)
print(open(os.path.join(root,"Annotations","000001.xml")).read()[:800])
