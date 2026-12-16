import urllib.request as urllib2
import json
import argparse
from os import path
import detect as inference

def youtube_search(options):
  DEVELOPER_KEY = __import__("os").environ["DEVELOPER_KEY"]
  cache = options.cache
  save_results = options.save
  detect = options.detect
  videos = []

  if not cache or not (path.exists("video_files.txt")) :
    q=options.q
    part="id,snippet"
    maxResults=str(options.max_results)
    videoLicense="creativeCommon"
    page_token= ""
    for i in range(0,4):#maxResults can't be greater than 50, so I call the API 4 times to get 200 results, each time with a different page token
      url =  'https://www.googleapis.com/youtube/v3/search?part='+part+'&pageToken='+page_token+'&maxResults='+maxResults+'&q='+q+'&license='+videoLicense+'&key='+DEVELOPER_KEY
      response = urllib2.urlopen(url)
      search_response = json.load(response)
      page_token = search_response["nextPageToken"]
      for search_result in search_response.get("items", []):
        if search_result["id"]["kind"] == "youtube#video":
          videos.append("https://youtu.be/"+search_result["id"]["videoId"])
        print('Task Completed!')
      #I remove repeated videos
      videos = list(set(videos))
  else:
    with open("video_files.txt","r") as fp:
      videos = fp.read().splitlines()
  if save_results:
    with open("video_files.txt","wb") as fp:
      for video in videos:
        fp.write((video + "\n").encode("utf-8"))

  if detect:  
    for video in videos:
      name = video.split('/')[-1]
      if not path.exists("./runs/detect/"+name):
        inference.run(source=video,detection_threshold=10,save_frames=True,device='0',name=name,nosave=True,augment=True,imgsz=(832,832))

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--q", help="Search term", default="cleaning")
  parser.add_argument("--max-results", help="Max results", default=50)
  parser.add_argument("--cache", help="Cached videos", default=True)
  parser.add_argument("--save", help="Save results to file", default=True)
  parser.add_argument("--detect", help="Object detection", default=True)
  args = parser.parse_args()
  youtube_search(args)
