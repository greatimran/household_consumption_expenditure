content = open('app.py', encoding='utf-8').read()
content = content.replace('use_container_width=True', "width='stretch'")
open('app.py', 'w', encoding='utf-8').write(content)
print('Done')
